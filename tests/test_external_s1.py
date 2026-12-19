"""CPU-only loss and interface checks. No model optimization or platform calls."""
import hashlib
import json
import unittest
from unittest import mock

import numpy as np
import torch

from experiments.tf_saci.external_s1_train import ExternalData, risk
from experiments.tf_saci.external_s1_stats import extra
from scripts import openi_external_s1 as entry
from scripts.prepare_jtt_s1_mask import identify


def spec(arm):
    return json.loads(entry.paths(arm)[0].read_bytes())


class ExternalTests(unittest.TestCase):
    def setUp(self):
        self.y = torch.arange(64) % 10
        self.z = torch.zeros(64, 10)
        self.z[torch.arange(64), self.y] = torch.linspace(-3, 3, 64)
        self.z.requires_grad_()

    def compare(self, loss, weights):
        z = self.z.detach().double().numpy()
        p = np.exp(z)
        p /= p.sum(1, keepdims=True)
        mask = np.eye(10)[self.y.numpy()]
        w = weights / weights.sum()
        self.assertAlmostEqual(loss.item(), float(-(np.log(p)*mask).sum(1) @ w), places=5)
        loss.backward()
        np.testing.assert_allclose(self.z.grad.numpy(), (p-mask)*w[:,None], rtol=2e-6, atol=1e-8)

    def callback(self, arm):
        policy = spec(arm)
        jtt = arm == "jtt_s1"
        data = ExternalData(None, object() if jtt else None, policy, None)
        rows = torch.arange(63, -1, -1)
        ids = np.stack([rows.numpy(), rows.numpy()+100, self.y.numpy()], 1)[::-1].copy()
        data.tables[0] = ids, (np.arange(64)%3 == 0).astype('u1') if jtt else None
        loss = data.task_loss(0, 0)(self.z, self.y, (rows, rows+100), 0, None)
        weights = np.where(rows.numpy()%3 == 0,20.,1.) if jtt else (np.arange(64)<13).astype(float)
        self.compare(loss, weights)
        self.assertEqual(data.error_exposures[0], 22 if jtt else 0)
        self.assertEqual(data.backward_calls[0], 1)
        self.assertEqual(data.loss_rows[0], [rows.tolist()])
        with self.assertRaisesRegex(ValueError, "identity"):
            data.objective(0, self.z, self.y, (rows, rows+101))

    def test_cvar_hook_13_value_gradient(self):
        self.callback("cvar_dro_s1")

    def test_jtt_hook_shuffled_20_value_gradient(self):
        self.callback("jtt_s1")

    def test_erm_limits(self):
        for errors, method in [(None, dict(name="cvar_dro",tail_fraction=1.)),
                               (self.y==0,dict(name="jtt_batch_weighted",upweight=1))]:
            self.z.grad = None
            self.compare(risk(self.z,self.y,errors,method),np.ones(64))

    def test_tie_and_boundary(self):
        for b,k in [(1,1),(5,1),(6,2),(64,13)]:
            z = torch.zeros(b,10,requires_grad=True)
            risk(z,self.y[:b],None,spec("cvar_dro_s1")["method"]).backward()
            self.assertEqual(int((z.grad.abs().sum(1)>0).sum()),k)

    def test_identify_and_reject_nonfinite(self):
        z = torch.zeros(4,10)
        z[2,3] = 1
        labels = torch.tensor([0,1,3,4])
        self.assertEqual(identify(z,labels).tolist(),[False,True,False,True])
        z[3,1] = float('nan')
        with self.assertRaises(ValueError):
            identify(z,labels)

    def test_identity_and_cost(self):
        policy = spec("jtt_s1")
        aux = policy["auxiliary"]
        self.assertEqual(aux["stage1_core"],sum(policy["identification"]["core_parts"].values()))
        self.assertEqual(aux["identification_core"],2*sum(
            s["full"]*policy["fit"][str(c)]["rows"] for c,s in enumerate(policy["cost"]["shapes"])))
        fit = np.arange(4)
        ids = np.stack([fit,fit,fit],1).astype("<i8")
        policy["fit"]["0"] = dict(rows=4,identity=hashlib.sha256(ids.tobytes()).hexdigest())
        data = ExternalData(None,object(),policy,None)
        with self.assertRaisesRegex(ValueError,"identity"):
            data.load_bias(0,fit,fit,fit[::-1])

    def test_weighted_rates_and_zero_support(self):
        counts = np.zeros((4,1000,4),dtype=np.int64)
        counts[0,:2,:3] = [[3,1,1],[4,3,1]]
        w = np.ones((2,1000))
        w[1,:2] = [2,0]
        info,other,rates = extra(counts,w)
        self.assertIsNone(info["C1"]["DHS_pct"])
        self.assertAlmostEqual(info["overall"]["unbound_pct"],200/7)
        self.assertAlmostEqual(other[-1,1,0],0)
        self.assertAlmostEqual(rates[-1,1,2],100)

    def test_independent_locks_and_environment(self):
        for arm in entry.ARMS:
            pin = entry.lf(entry.paths(arm)[1])
            with self.assertRaisesRegex(ValueError, "LOCKED"):
                entry.authorize(["--arm",arm,"--source_lock_sha256",pin,"--confirm_full","true"])
            with self.assertRaisesRegex(ValueError, "wrong launch lock"):
                entry.verify_sources(next(a for a in entry.ARMS if a!=arm),pin)
            env = dict(spec(arm)["environment_except_uuid"],gpu_uuid="mock")
            with mock.patch.object(entry.job,"environment",return_value=env):
                self.assertEqual(entry.environment(spec(arm)),env)
                env["numpy"] = "wrong"
                with self.assertRaisesRegex(ValueError,"drift"):
                    entry.environment(spec(arm))

    def test_recovery_must_return_before_inference(self):
        root = mock.MagicMock()
        with mock.patch.object(entry.job,"package_recovery_outputs"), mock.patch.object(entry.job,"write"), \
             mock.patch.object(entry.job,"sha",return_value="mock"), mock.patch.object(entry.job,"upload") as upload, \
             mock.patch.object(entry.multiprocessing,"get_context") as spawn:
            def publish(paired):
                entry.publish_then_infer(object(),root,[],dict(paired=paired),root,0,spec("jtt_s1"))
            upload.side_effect = RuntimeError("upload failed")
            with self.assertRaisesRegex(RuntimeError,"upload failed"):
                publish(True)
            upload.side_effect = None
            with self.assertRaisesRegex(ValueError,"pairing"):
                publish(False)
            spawn.assert_not_called()
            proc = spawn.return_value.Process.return_value
            proc.exitcode = 0
            proc.is_alive.return_value = False
            publish(True)
            self.assertIs(spawn.return_value.Process.call_args.kwargs["target"], entry.infer)
            proc.start.assert_called_once()
            self.assertEqual(upload.call_count,4)
