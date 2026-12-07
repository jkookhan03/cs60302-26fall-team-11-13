"""Synthetic end-to-end follow-ups: no CUDA execution or network access."""

from argparse import Namespace
from contextlib import ExitStack, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.run_qwen7b import ServerWorkspace, run_stage
from scripts.run_qwen7b_followups import Followups, ablation_policies, fresh_windows, read_score_rows
from src.allocation import FP16, Policy, rank_candidates
from src.records import RunBudget, digest, load_json, save_json


class FakeScorer:
    def __init__(self):
        self.w, self.kv = FP16.w, FP16.kv
        self.calls = 0
        self.fail_at = None

    def apply_policy(self, w, kv):
        self.w, self.kv = w, kv

    def score(self, tokens):
        self.calls += 1
        if self.calls == self.fail_at:
            raise RuntimeError("interrupted")
        nll = 3 + tokens[0]/1000 + sum(((16-w)*(i+1)+(16-kv)*(28-i))/1e5
                  +(16-w)*(16-kv)*(i+1)/1e7 for i,(w,kv) in enumerate(zip(self.w,self.kv)))
        return nll*768, 768

    def smoke(self, tokens):
        return {"cpu_test":True}

    def environment(self):
        return {"gpu":"synthetic","model":"7B-test","logits_projection_dtype":"fp32"}

    def runtime_stats(self):
        return {"peak_allocated_mib":None,"peak_reserved_mib":None}


class FollowupTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        model = root / "model"
        model.mkdir()
        save_json(model / "config.json", {"model_type":"qwen2","num_hidden_layers":28,"hidden_size":3584,
                  "num_attention_heads":28,"num_key_value_heads":4,"intermediate_size":18944,"vocab_size":152064})
        (model / "model.safetensors").write_bytes(b"synthetic; never loaded")
        args = Namespace(output_dir=root / "base", model_dir=model, chunk_tokens=128, train_documents=4,
                         sdpa_backend="math", logits_precision="fp32", stage="all", runner=None, candidate_rank=1)
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(redirect_stdout(StringIO()))
        self.stack.enter_context(patch("transformers.AutoTokenizer.from_pretrained"))
        self.stack.enter_context(patch("scripts.run_qwen7b._split_rows", return_value=[]))
        self.stack.enter_context(patch("scripts.run_qwen7b.select_windows", side_effect=lambda rows,split,tok,n,seq,seed:
            [{"id":f"{split}:{i:06d}:000000","document_id":f"{split}:{i:06d}","start":0,"tokens":[i+1]*seq} for i in range(n)]))
        self.base = ServerWorkspace(args, {"gpu_uuid":"fake"})
        self.fake = FakeScorer()
        self.base._scorer = self.fake
        run_stage(self.base,args,RunBudget(0))
        save_json(self.base.root / "environment.json", {"protocol_id":self.base.protocol_id,
                  "runtime":self.base.runtime,"scorer":self.fake.environment()})
        self.follow = Followups(self.base,root / "follow",self.base.runtime)
        self.before = {str(p.relative_to(self.base.root)):p.read_bytes() for p in self.base.root.rglob('*') if p.is_file()}
        self.stack.enter_context(patch("scripts.run_qwen7b_followups._split_rows", return_value=[]))
        self.stack.enter_context(patch("scripts.run_qwen7b_followups.fresh_windows", side_effect=lambda *a,**kw:
            [{"id":f"train:{i:06d}:000000","document_id":f"train:{i:06d}","start":0,"tokens":[i]*1024} for i in range(100,132)]))

    def assert_base_unchanged(self):
        after = {str(p.relative_to(self.base.root)):p.read_bytes() for p in self.base.root.rglob('*') if p.is_file()}
        self.assertEqual(after,self.before)

    def test_ablations_resume_and_preserve_base(self):
        self.follow.prepare()
        self.assertFalse((self.follow.root / "fresh_windows.json").exists())
        self.fake.fail_at=self.fake.calls+3
        with self.assertRaisesRegex(RuntimeError,"interrupted"):
            self.follow.run_ablation('run09',RunBudget(0))
        checkpoint=self.follow.root / "scores/fresh.csv"
        self.assertTrue(checkpoint.exists())
        self.fake.fail_at=None
        a=self.follow.run_ablation('run09',RunBudget(0))
        b=self.follow.run_ablation('run10',RunBudget(0))
        self.assertEqual(a['scores']['independent']['n_documents'],32)
        self.assertEqual(b['scores']['independent']['nll'],a['scores']['independent']['nll'])
        calls=self.fake.calls
        self.follow.run_ablation('run09',RunBudget(0))
        self.follow.run_ablation('run10',RunBudget(0))
        self.assertEqual(calls,self.fake.calls)
        self.assert_base_unchanged()

    def response(self, formula=False):
        base=self.follow.core_policies['independent']
        if formula:
            policies=[Policy.from_json(x) for x in self.follow.core['candidates']['interaction']]
            raw=[]
            for p in policies:
                item={}
                for name,axis,chosen in [('w_swap',base.w,p.w),('kv_swap',base.kv,p.kv)]:
                    item[name]=None if axis==chosen else [next(i for i in range(28) if axis[i]==8 and chosen[i]==4),next(i for i in range(28) if axis[i]==4 and chosen[i]==8)]
                raw.append(item)
        else:
            # Four different valid swaps, not copied from validation/test scores.
            drop=base.w.index(8)
            raw=[{'w_swap':[drop,i],'kv_swap':None} for i,b in enumerate(base.w) if b==4][:4]
        path=self.follow.root / 'response.json'
        path.write_text(json.dumps(raw))
        return path

    def test_c_validation_test_and_immutable_response(self):
        self.follow.prepare()
        with self.assertRaises(ValueError):
            self.follow.proposal()
        with self.assertRaises(FileNotFoundError):
            self.follow.c_test(RunBudget(0))
        response=self.response()
        lock=self.follow.c_validate(RunBudget(0),response,'synthetic proposer')
        report=self.follow.c_test(RunBudget(0))
        self.assertEqual(len(lock['candidates']['llm']),4)
        self.assertIn('Post-hoc',report['scope'])
        calls=self.fake.calls
        self.follow.c_validate(RunBudget(0))
        self.follow.c_test(RunBudget(0))
        self.assertEqual(calls,self.fake.calls)
        response.write_text('[]')
        with self.assertRaisesRegex(ValueError,'already locked'):
            self.follow.proposal(response,'synthetic proposer')
        self.assert_base_unchanged()

    def test_c_identical_candidates_reuse_base_scores_and_zero_contrast(self):
        self.follow.prepare()
        response=self.response(formula=True)
        calls=self.fake.calls
        lock=self.follow.c_validate(RunBudget(0),response,'synthetic proposer')
        report=self.follow.c_test(RunBudget(0))
        self.assertEqual(lock['proposal_overlap'],4)
        self.assertEqual(calls,self.fake.calls)
        self.assertEqual(report['contrasts']['gain_C']['estimate'],0)
        self.assertTrue(report['contrasts']['gain_C']['same_policy'])
        self.assertEqual(report['cost']['followup_measured_scores'],0)
        self.assert_base_unchanged()

    def test_bad_response_requires_single_constraint_repair(self):
        self.follow.prepare()
        path=self.follow.root / 'bad.json'
        path.write_text('[]')
        with self.assertRaises(ValueError):
            self.follow.proposal(path,'synthetic proposer',1)
        response=self.response()
        with self.assertRaisesRegex(ValueError,'constraint-only repair'):
            self.follow.proposal(response,'synthetic proposer',1)
        self.assertEqual(len(self.follow.proposal(response,'synthetic proposer',2)),4)

    def test_wrong_runtime_and_checkpoint_rejected(self):
        self.follow.prepare()
        self.follow.runtime={'gpu_uuid':'different'}
        with self.assertRaisesRegex(ValueError,'exact original'):
            self.follow.ready(RunBudget(0))
        self.follow.runtime=self.base.runtime
        self.follow.run_ablation('run09',RunBudget(0))
        with self.assertRaises(ValueError):
            read_score_rows(self.follow.root/'scores/fresh.csv','wrong-run',{w['id'] for w in self.follow.fresh()})
        with self.assertRaisesRegex(ValueError,'separate sibling'):
            Followups(self.base,self.base.root,self.base.runtime)


class SelectionTest(unittest.TestCase):
    def test_fresh_sampler_excludes_whole_articles_and_is_repeatable(self):
        rows=['',' = A = ','',' text A','',' = B = ','',' text B','',' = C = ','',' text C','']
        tokenize=lambda text:[1 if 'A' in text else 2]*1100
        a=fresh_windows(rows,tokenize,{'train:000001'},count=2)
        self.assertEqual(a,fresh_windows(rows,tokenize,{'train:000001'},count=2))
        self.assertNotIn('train:000001',{w['document_id'] for w in a})
        self.assertTrue(all(len(w['tokens'])==1024 for w in a))

    def test_run10_can_select_rank1_without_fabricating_a_different_policy(self):
        effects={i:{'s_w':i/100,'s_kv':(28-i)/100,'interaction':-i/1000} for i in range(28)}
        base,sens,joint=rank_candidates(effects)
        core={'policies':{'independent':base.to_json(),'sensitivity':sens[0].to_json(),'interaction':joint[0].to_json()},
              'candidates':{'interaction':[p.to_json() for p in joint]},
              'validation_nll':{p.key:i+1 for i,p in enumerate(joint)}}
        p09,p10,rank=ablation_policies(core)
        self.assertEqual(rank,1)
        self.assertEqual(p10['formula_only'],p10['candidates_only'])
        self.assertEqual(p09['interaction_surrogate_only'],p09['interaction_round1'])


if __name__=='__main__':
    unittest.main()
