"""The published chip model's own network (OpenAI's weights) on the processor, with the chip file's exact
input and output names, types, shapes and rounding. Everything around the chip then runs as on the phone."""
import json,os,sys,torch,onnx
from onnx import helper,TensorProto as T
from transformers import WhisperConfig,WhisperForConditionalGeneration
torch.set_grad_enabled(False)
out=sys.argv[1]; meta={f['filename'].split('/')[-1]:f for f in json.load(open('meta.json'))['model_files']}
TINY=len(sys.argv)>2  # random weights and one encoder layer: only tries the export
if TINY:
    c=WhisperConfig.from_dict(dict(d_model=1280,encoder_layers=1,decoder_layers=4,encoder_attention_heads=20,decoder_attention_heads=20,
        encoder_ffn_dim=256,decoder_ffn_dim=256,num_mel_bins=128,vocab_size=51866,max_source_positions=1500,max_target_positions=448)); c._attn_implementation='eager'
    w=WhisperForConditionalGeneration(c)
else: w=WhisperForConditionalGeneration.from_pretrained('openai/whisper-large-v3-turbo',torch_dtype=torch.float32,attn_implementation='eager')
w.eval()
if not TINY:  # what OpenAI's untouched model writes for the same clips, to judge ours by
    import numpy as np,wave
    from transformers import WhisperProcessor
    p=WhisperProcessor.from_pretrained('openai/whisper-large-v3-turbo')
    with wave.open('../../app/src/diagnostics/assets/speed-test.wav') as f:
        assert (f.getframerate(),f.getnchannels(),f.getsampwidth())==(16000,1,2); pcm=np.frombuffer(f.readframes(f.getnframes()),'<i2').astype('float32')/32768
    with open(out+'/original.txt','w') as f:
        for n in (40000,80000,128000,176000):
            ids=w.generate(p(pcm[:n],sampling_rate=16000,return_tensors='pt').input_features,language='en',task='transcribe',do_sample=False,num_beams=1)
            text=p.batch_decode(ids,skip_special_tokens=True)[0].strip(); print('original',n,text,flush=True); f.write(f'{n}\t{text}\n')
w.config.return_dict=False; w.config.tie_word_embeddings=False; w.config.mask_neg=-100.0
plain=w.model.encoder; cross=[(l.encoder_attn.k_proj,l.encoder_attn.v_proj) for l in w.model.decoder.layers]
class Enc(torch.nn.Module):
    """OpenAI's encoder, then each decoder layer's cross-attention keys and values, one head after another as the chip file has them."""
    def __init__(s): super().__init__(); s.m=plain; s.k=torch.nn.ModuleList(k for k,_ in cross); s.v=torch.nn.ModuleList(v for _,v in cross)
    def forward(s,x):
        h=s.m(x,return_dict=False)[0]; out=[]
        for k,v in zip(s.k,s.v): out += [k(h).view(1500,20,64).permute(1,2,0).unsqueeze(1), v(h).view(1500,20,64).permute(1,0,2).unsqueeze(1)]
        return tuple(out)
enc=Enc()
class Dec(torch.nn.Module):
    """OpenAI's decoder for one token at a time, with the chip file's memory: 199 earlier places, the newest last."""
    def __init__(s): super().__init__(); s.m=w.model.decoder
    def forward(s,ids,mask,*a):
        kv,pos=a[:-1],a[-1].to(torch.int64); d=s.m; x=d.embed_tokens(ids)+d.embed_positions.weight[pos].unsqueeze(0); new=[]
        def attend(att,h,k,v,mask=None):
            score=torch.matmul(att.q_proj(h).view(20,1,1,64),k)*64**-0.5
            if mask is not None: score=score+mask
            return att.out_proj(torch.matmul(torch.softmax(score,-1),v).view(1,1,1280))
        for i,l in enumerate(d.layers):
            h=l.self_attn_layer_norm(x); t=l.self_attn
            k=torch.cat([kv[2*i],t.k_proj(h).view(20,1,64,1)],3); v=torch.cat([kv[2*i+1],t.v_proj(h).view(20,1,1,64)],2)
            x=x+attend(t,h,k,v,mask); new+=[k[:,:,:,1:],v[:,:,1:,:]]
            x=x+attend(l.encoder_attn,l.encoder_attn_layer_norm(x),kv[8+2*i],kv[9+2*i])
            x=x+l.fc2(l.activation_fn(l.fc1(l.final_layer_norm(x))))
        return (torch.nn.functional.linear(d.layer_norm(x),d.embed_tokens.weight).view(1,51866,1,1),)+tuple(new)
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
build('encoder',enc)
build('decoder',Dec().eval())
