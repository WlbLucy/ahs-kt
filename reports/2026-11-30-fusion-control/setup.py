from pathlib import Path
import shutil,json
r=Path('/root/autodl-tmp/ahs-kt');old=r/'experiments/ahs_improve_20261123';e=r/'experiments/fusion_control_20261130';e.mkdir(exist_ok=True)
for d in ['src','scripts']:
 if not (e/d).exists():shutil.copytree(old/d,e/d)
if not (e/'data').exists():(e/'data').symlink_to(r/'data',target_is_directory=True)
(e/'configs').mkdir(exist_ok=True)
p=e/'src/ahskt/models/encoders.py';s=p.read_text().replace('import tensorflow as tf','import os\nimport tensorflow as tf',1)
s=s.replace('self.last_attention_weights = None\n\n    def _cluster_state','''self.last_attention_weights = None
        self.control_fusion = os.environ.get("AHS_CONTROL_FUSION", "attention")
        self.tensor_rank = int(os.environ.get("AHS_TENSOR_RANK", "4"))
        if self.control_fusion == "tensor":
            self.tensor_factors = [self.add_weight(name="tensor_factor_"+str(i),shape=(self.behavior_dim+1,self.tensor_rank,self.behavior_dim),initializer="glorot_normal") for i in range(3)]
            self.tensor_rank_weight = self.add_weight(name="tensor_rank_weight",shape=(self.tensor_rank,),initializer=tf.keras.initializers.Constant(1./self.tensor_rank))
            self.tensor_bias = self.add_weight(name="tensor_bias",shape=(self.behavior_dim,),initializer="zeros")

    def _cluster_state''')
s=s.replace('numeric_state = self._attention_state(feature_tokens, difficulty_state, training=training)','''if self.control_fusion == "tensor":
                products = []
                for i in range(3):
                    token = feature_tokens[:,:,i,:]
                    padded = tf.concat([token,tf.ones_like(token[:,:,:1])],axis=-1)
                    products.append(tf.einsum("btd,drh->btrh",padded,self.tensor_factors[i]))
                numeric_state = tf.nn.relu(tf.reduce_sum(products[0]*products[1]*products[2]*self.tensor_rank_weight[None,None,:,None],axis=2)+self.tensor_bias)
                self.last_attention_weights = None
            else:
                numeric_state = self._attention_state(feature_tokens, difficulty_state, training=training)''');p.write_text(s)
p=e/'src/ahskt/training/engine.py';s=p.read_text().replace('best_valid_auc = -np.inf','''model(next(iter(valid_dataset)), training=False)
    print(json.dumps({"event":"parameter_count","parameters":model.count_params(),"trainable_parameters":sum(int(np.prod(v.shape)) for v in model.trainable_variables)}),flush=True)
    best_valid_auc = -np.inf''');p.write_text(s)
jobs=[]
for seed in [2024,2025,2026]:
 for mode,rank in [('attention',4),('tensor',4),('tensor',8)]:
  q=json.loads((old/'configs'/f'junyi_p3_lr0015_s{seed}.json').read_text());name=f'junyi_{mode}_r{rank}_s{seed}';q['task_name']=name;q['training'].update(epochs=60,patience=10);q['dataset']['test_path']=q['dataset']['valid_path'];q['outputs']['root_dir']='outputs/'+name;f=e/'configs'/f'{name}.json';f.write_text(json.dumps(q,indent=2));jobs.append({'name':name,'mode':mode,'rank':rank,'config':str(f)})
(e/'manifest.json').write_text(json.dumps({'protocol':'Junyi fixed AHS backbone; same input preprocessing/behavior tokens/clusters/state/optimizer/lr/dropout/data and seed list; only attention aggregation vs low-rank multiplicative fusion adapted from LBKT fusion equation; not a reproduction of full LBKT or its DBEQ; rank4/8 parameter counts reported; validation-only screening; test never loaded','jobs':jobs},indent=2))
(e/'run_candidates.py').write_text('''import os,json,subprocess
from pathlib import Path
r=Path(__file__).resolve().parent
for j in json.loads((r/'manifest.json').read_text())['jobs']:
 if (r/'outputs'/j['name']/(j['name']+'_metrics.json')).exists():continue
 env=dict(os.environ,OMP_NUM_THREADS='4',TF_CPP_MIN_LOG_LEVEL='2',PYTHONUNBUFFERED='1',AHSKT_GPU_LIMIT_MIB='8192',AHS_CONTROL_FUSION=j['mode'],AHS_TENSOR_RANK=str(j['rank']))
 print('START '+j['name'],flush=True)
 with (r/(j['name']+'.log')).open('a') as f:code=subprocess.call(['/root/miniconda3/envs/ahskt/bin/python','scripts/train_validation.py','--config',j['config']],cwd=r,env=env,stdout=f,stderr=subprocess.STDOUT)
 print('EXIT '+j['name']+' '+str(code),flush=True)
 if code:raise SystemExit(code)
''')
print('prepared',len(jobs))
