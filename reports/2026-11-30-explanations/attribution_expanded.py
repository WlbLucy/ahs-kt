import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
import sys,json,time,itertools
from pathlib import Path
import numpy as np
import tensorflow as tf
R=Path('/root/autodl-tmp/ahs-kt/experiments/confirm_20261124');sys.path.insert(0,str(R/'src'))
for g in tf.config.list_physical_devices('GPU'):tf.config.set_logical_device_configuration(g,[tf.config.LogicalDeviceConfiguration(memory_limit=8192)])
tf.config.threading.set_intra_op_parallelism_threads(4);tf.config.threading.set_inter_op_parallelism_threads(2)
from ahskt.config import load_config
from ahskt.data.dataset import load_bundle_from_config
from ahskt.models.ahs_kt import AHSKTModel
from ahskt.training.engine import evaluate
REFERENCE=os.environ.get('AHS_REFERENCE','median')
O=R.parent/('explanations_expanded_20261130_'+REFERENCE);O.mkdir(exist_ok=True)
protocol={'checkpoint':'nine fixed full_models from confirm_20261124; no training/model selection','split':'validation only; validation path substituted for test before loading','n_sequences':512,'sample_seed':1130,'target':'last valid response; all inputs after its preceding source step masked from behavioral attribution','method':'Integrated Gradients; 16 intervals pilot then32; trapezoidal; continuous numeric paths only; fixed IDs/difficulty/clusters','baseline':'training valid-position '+REFERENCE+' per numeric field; padded positions unchanged','groups':[['attempts'],['hints'],['speed','speed_relative_student','speed_relative_question']],'ranking':'compare IG, gradient times input difference, source-step attention; absolute group attribution to target logit; joint all-history group replacement; random comparison all six channel permutations','scope':'conditional numeric behavioral paths, not full behavior including cluster paths'}
(O/'protocol.json').write_text(json.dumps(protocol,indent=2));manifest=json.loads((R/'manifest.json').read_text())
for item in manifest['full_models']:
 ds=item['dataset'];seed=item['seed'];out=O/f'{ds}_s{seed}';out.mkdir(exist_ok=True)
 if (out/'summary.json').exists():continue
 print('START',ds,seed,flush=True);start=time.time();cfg=load_config(item['config_path'],R);cfg.dataset.test_path=cfg.dataset.valid_path;train,valid,_=load_bundle_from_config(cfg)
 model=AHSKTModel(cfg.model);vds=valid.to_tf_dataset(cfg.training.batch_size,False,seed);model(next(iter(vds)),training=False);status=tf.train.Checkpoint(model=model).restore(item['checkpoint_path']);status.expect_partial();status.assert_existing_objects_matched();vm=evaluate(model,vds);assert abs(vm['auc']-item['best_valid_auc'])<1e-5
 a=valid.as_dict();ta=train.as_dict();rng=np.random.RandomState(1130);eligible=np.flatnonzero((a['mask'][:,:-1]*a['mask'][:,1:]).sum(axis=1)>0);ix=rng.choice(eligible,min(512,len(eligible)),replace=False);pos=np.array([np.flatnonzero(a['mask'][i,:-1]*a['mask'][i,1:])[-1] for i in ix]);fields=sum(protocol['groups'],[])
 refs={k:float((np.median if REFERENCE=='median' else np.mean)(ta[k][ta['mask']>0])) for k in fields};result=[]
 for startix in range(0,len(ix),16):
  ids=ix[startix:startix+16];ps=pos[startix:startix+16];batch={k:tf.constant(v[ids]) for k,v in a.items()};n=len(ids);loc=tf.constant(np.stack([np.arange(n),ps],1),tf.int32)
  x={k:batch[k] for k in fields};hist=(np.arange(a['mask'].shape[1])[None,:]<=ps[:,None])&(a['mask'][ids]>0);base={k:tf.where(hist,tf.ones_like(x[k])*refs[k],x[k]) for k in fields};delta={k:x[k]-base[k] for k in fields}
  def pred(vals):return tf.gather_nd(model({**batch,**vals},training=False),loc)
  original=pred(x).numpy();reference=pred(base).numpy();attrs={}
  for steps in [16,32]:
   grads={k:tf.zeros_like(x[k]) for k in fields}
   for j in range(steps+1):
    vals={k:base[k]+(j/steps)*delta[k] for k in fields}
    with tf.GradientTape() as tape:
     tape.watch(list(vals.values()));z=pred(vals);zsum=tf.reduce_sum(z)
    gs=tape.gradient(zsum,list(vals.values()));w=.5 if j in [0,steps] else 1.
    for k,g in zip(fields,gs):grads[k]+=w*(tf.zeros_like(x[k]) if g is None else g)
   attrs[steps]={k:(delta[k]*grads[k]/steps).numpy() for k in fields}
  group=np.stack([sum(attrs[32][k].sum(1) for k in f) for f in protocol['groups']],1);total=group.sum(1);residual=total-(original-reference)
  with tf.GradientTape() as tape:
   tape.watch(list(x.values()));target_sum=tf.reduce_sum(pred(x))
  gx=tape.gradient(target_sum,list(x.values()))
  grad_input={k:(delta[k]*(tf.zeros_like(x[k]) if g is None else g)).numpy() for k,g in zip(fields,gx)}
  grad_group=np.stack([sum(grad_input[k].sum(1) for k in fs) for fs in protocol['groups']],1)
  weight=model.behavior_attention_weights()[np.arange(n),ps]
  order=np.argsort(-np.abs(group),axis=1);curves=[]
  for ordering in [order,np.argsort(-np.abs(grad_group),axis=1),np.argsort(-weight,axis=1)]+[np.tile(p,(n,1)) for p in itertools.permutations(range(3))]:
   vals=dict(x);curve=[original]
   for count in range(3):
    for g,fs in enumerate(protocol['groups']):
     sel=tf.constant((ordering[:,count]==g)[:,None])
     for k in fs:vals[k]=tf.where(sel,base[k],vals[k])
    curve.append(pred(vals).numpy())
   curves.append(np.stack(curve,1))
  timeattr=np.stack([sum(attrs[32][k] for k in fs) for fs in protocol['groups']],2)
  result.append({'ids':ids,'pos':ps,'original':original,'reference':reference,'group':group,'grad_input_group':grad_group,'source_weights':weight,'residual':residual,'curves':np.stack(curves,1),'timeattr':timeattr,'integration_difference':np.stack([sum((attrs[32][k]-attrs[16][k]).sum(1) for k in fs) for fs in protocol['groups']],1)})
  print(json.dumps({'dataset':ds,'seed':seed,'sequences_done':min(startix+16,len(ix)),'seconds':time.time()-start,'mean_abs_completeness_error':float(np.abs(residual).mean())}),flush=True)
 data={k:np.concatenate([q[k] for q in result]) for k in result[0]};np.savez_compressed(out/'attributions.npz',**data)
 summary={'dataset':ds,'seed':seed,'n':len(ix),'validation_auc':vm['auc'],'checkpoint_path':item['checkpoint_path'],'baseline_values':refs,'replacement_curve_order':['IG','gradient_times_input_difference','source_attention']+['random_'+str(i) for i in range(6)],'mean_abs_completeness_error':float(np.abs(data['residual']).mean()),'mean_absolute_group_attribution':np.abs(data['group']).mean(0).tolist(),'seconds':time.time()-start}
 (out/'summary.json').write_text(json.dumps(summary,indent=2));print('DONE',json.dumps(summary),flush=True);tf.keras.backend.clear_session()
print('ALL COMPLETE',flush=True)
