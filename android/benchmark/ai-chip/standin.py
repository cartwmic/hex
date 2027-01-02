"""The published chip model's own network (Qualcomm's code, OpenAI's weights) on the processor, with the chip file's exact
input and output names, types, shapes and rounding. Everything around the chip then runs as on the phone."""
import json,os,sys,torch,onnx
from onnx import helper,TensorProto as T
from transformers import WhisperForConditionalGeneration
from model_adaptation import monkey_patch_model
torch.set_grad_enabled(False)
out=sys.argv[1]; meta={f['filename'].split('/')[-1]:f for f in json.load(open('meta.json'))['model_files']}
w=WhisperForConditionalGeneration.from_pretrained('openai/whisper-large-v3-turbo',torch_dtype=torch.float32,attn_implementation='eager')
w.config.return_dict=False; w.config.tie_word_embeddings=False; w.config.mask_neg=-100.0
monkey_patch_model(w.model); w.eval()
class Enc(torch.nn.Module):
    def __init__(s): super().__init__(); s.m=w.get_encoder()
    def forward(s,x):
        r=s.m(x)[0]; flat=[]
        for k in r: flat += list(k) if isinstance(k,(tuple,list)) else [k]
        return tuple(flat)
class Dec(torch.nn.Module):
    def __init__(s): super().__init__(); s.m=w.get_decoder()
    def forward(s,ids,mask,*a):
        kv,pos=a[:-1],a[-1].to(torch.int64)
        l,c=s.m(input_ids=ids,attention_mask=mask,past_key_values=[(kv[i],kv[i+1]) for i in range(0,8,2)],cross_attn_past_key_value=[(kv[i],kv[i+1]) for i in range(8,16,2)],position_ids=pos)
        return (l,)+tuple(x for p in c for x in p)
Q={'DTYPE_UINT16':T.UINT16,'DTYPE_UINT8':T.UINT8}
def build(name,mod):
    spec=meta[name+'.onnx']; d=f'{out}/{name}_onnx'; os.makedirs(d,exist_ok=True)
    args=tuple(torch.zeros(t['shape'],dtype=torch.int32 if 'INT32' in t['dtype'] and 'UINT' not in t['dtype'] else torch.float32) for t in spec['inputs'])
    ins=[t['name'] for t in spec['inputs']]; outs=[t['name'] for t in spec['outputs']]
    torch.onnx.export(mod,args,d+'/raw.onnx',input_names=ins,output_names=outs,opset_version=17,dynamo=False,do_constant_folding=False)
    m=onnx.load(d+'/raw.onnx'); g=m.graph; 
    for o in list(m.opset_import):
        if o.domain in('','ai.onnx'): o.version=21
    nodes=[]; tail=[]
    def q(t): 
        p=t['quantization_parameters']; n=t['name']; ty=Q[t['dtype']]
        g.initializer.append(helper.make_tensor(n+'_scale',T.FLOAT,[],[p['scale']])); g.initializer.append(helper.make_tensor(n+'_zp',ty,[],[p['zero_point']])); return ty
    def rename(old,new,inputs):
        for x in g.node:
            l=x.input if inputs else x.output
            for i,v in enumerate(l):
                if v==old: l[i]=new
    for t,v in zip(spec['inputs'],g.input):
        assert v.name==t['name']
        if t.get('quantization_parameters'):
            ty=q(t); rename(v.name,v.name+'_f',True); v.type.tensor_type.elem_type=ty
            nodes.append(helper.make_node('DequantizeLinear',[v.name,v.name+'_scale',v.name+'_zp'],[v.name+'_f']))
    for t,v in zip(spec['outputs'],g.output):
        assert v.name==t['name']; ty=q(t); rename(v.name,v.name+'_f',False); rename(v.name,v.name+'_f',True); v.type.tensor_type.elem_type=ty
        got=[x.dim_value for x in v.type.tensor_type.shape.dim]; assert got==t['shape'],(v.name,got,t['shape'])
        tail.append(helper.make_node('QuantizeLinear',[v.name+'_f',v.name+'_scale',v.name+'_zp'],[v.name]))
    allnodes=nodes+list(g.node)+tail; del g.node[:]; g.node.extend(allnodes)
    onnx.save(m,f'{d}/{name}.onnx',save_as_external_data=True,all_tensors_to_one_file=True,location=name+'.bin',size_threshold=1024)
    for f in os.listdir(d):
        if f not in(name+'.onnx',name+'.bin'): os.unlink(d+'/'+f)
    print(name,'built',os.listdir(d),flush=True)
build('encoder',Enc()); build('decoder',Dec())
