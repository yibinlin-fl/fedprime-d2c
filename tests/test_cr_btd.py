"""Only the CR-BTD delta. CPU, no training loop, data download or inference."""
from copy import deepcopy
from unittest import TestCase, mock

import numpy as np
import torch

from experiments.tf_saci.cr_btd import build, policy
from experiments.tf_saci.cr_btd_train import TailData, weighted_poe
from experiments.tf_saci.cr_btd_stats import screen
from experiments.tf_saci.cross_client_phase2a_train import private_objective
from scripts import openi_cr_btd_s1 as entry


class TestBTD(TestCase):
    def test_weighted_gradient_and_m2_reduction(self):
        z = torch.linspace(-1., 2., 60, dtype=torch.double).reshape(6,10).square().requires_grad_()
        b = torch.arange(60, dtype=torch.double).reshape(6,10).sin()
        b[0] = 0
        b.requires_grad_()
        y = torch.tensor([2,4,6,7,8,9])
        w = torch.tensor([1,.57,.57,.57,1.14,1.14], dtype=z.dtype, requires_grad=True)
        actual = weighted_poe(z,y,b,w)
        p = (z+.5*b).softmax(1)
        per = -p[torch.arange(6),y].log()
        torch.testing.assert_close(actual,(w*per).sum()/6)
        self.assertNotAlmostEqual(actual.item(),((w*per).sum()/w.sum()).item())
        actual.backward()
        torch.testing.assert_close(z.grad,(p-torch.nn.functional.one_hot(y,10))*w[:,None]/6)
        self.assertIsNone(b.grad)
        self.assertIsNone(w.grad)
        ids = torch.arange(6)
        table = dict(sample_ids=ids.numpy(),source_ids=ids.numpy(),bias=b.detach().numpy(),labels=y.numpy())
        old = private_objective(z,y,(ids,ids),table)
        new = weighted_poe(z,y,b,torch.ones_like(w))
        torch.testing.assert_close(new,old)
        torch.testing.assert_close(torch.autograd.grad(new,z)[0],torch.autograd.grad(old,z)[0])
        torch.testing.assert_close(weighted_poe(z[:1],y[:1],b[:1],w[:1]),
                                   torch.nn.functional.cross_entropy(z[:1],y[:1]),rtol=0,atol=0)

    def test_ties_and_identity(self):
        y = np.arange(101)%2
        y[-1] = 2
        ids = np.arange(len(y))
        table = dict(sample_ids=ids,source_ids=1000+ids,labels=y,bias=np.zeros((101,10)))
        support = np.broadcast_to(np.arange(10)<2,(101,10))
        w,q,_ = build(0,table,support,ids%5)
        self.assertEqual(w[-1],1.)
        self.assertEqual(q[-1],0)
        self.assertEqual(int((q==4).sum()),26)
        for label in (0,1):
            self.assertAlmostEqual(w[y==label].mean(),1.)
        data = TailData.__new__(TailData)
        data.tables = {0:dict(table,weights=w)}
        with self.assertRaisesRegex(ValueError,"identity"):
            data.objective(0,torch.zeros(1,10),torch.tensor([0]),(torch.tensor([0]),torch.tensor([1])))

    def test_thresholds_and_reference(self):
        def row(d,hi):
            return dict(delta=d, source_bootstrap_95=[-20,hi])
        p = dict(dsa=row(-.015,-1e-8), top1_net_pp=row(-2,-.01), clean=row(-3,-1),
                 mixed=row(-.5,1),per_client_intervals={k:[row(-6,-5) for _ in range(4)] for k in ("clean","mixed")})
        m0 = deepcopy(p)
        m0["clean"] = row(-2,-1)
        def result():
            return screen(p,m0,technical_pass=True)["decision"]
        self.assertEqual(result(),"SCREENING_PASS")
        self.assertEqual(screen(p,m0,technical_pass=False)["decision"],"TECHNICAL_HOLD")
        for k in ("dsa","top1_net_pp"):
            old = p[k]
            p[k] = row(old["delta"],0)
            self.assertEqual(result(),"STOP")
            p[k] = old
        m0["clean"] = row(-2.001,-.01)
        self.assertEqual(result(),"STOP")
        m0["clean"] = row(-3,0)
        self.assertEqual(result(),"SCREENING_PASS")
        m0["per_client_intervals"]["mixed"][1] = row(-6,-5.001)
        self.assertEqual(result(),"STOP")

    def test_authorization_and_environment(self):
        with mock.patch.object(entry,"verify_sources",return_value={"launch_authorized":False}):
            with self.assertRaisesRegex(ValueError,"LOCKED"):
                entry.authorize(["--source_lock_sha256","0"*64,"--confirm_full","true"])
        env = dict(policy()["environment_except_uuid"],gpu_uuid="test")
        with mock.patch.object(entry.job,"environment",return_value=env):
            self.assertEqual(entry.environment(),env)
            env["numpy"] = "wrong"
            with self.assertRaisesRegex(ValueError,"drift"):
                entry.environment()

    def test_recovery_first(self):
        root = mock.MagicMock()
        with mock.patch.object(entry.job,"package_recovery_outputs"), mock.patch.object(entry.job,"write"), \
             mock.patch.object(entry.job,"sha",return_value="mock"), mock.patch.object(entry.job,"upload") as upload, \
             mock.patch.object(entry.multiprocessing,"get_context") as spawn:
            upload.side_effect = RuntimeError("upload failed")
            with self.assertRaisesRegex(RuntimeError,"upload failed"):
                entry.publish_then_infer(object(),root,[],dict(paired=True),root,0)
            upload.side_effect = None
            with self.assertRaisesRegex(ValueError,"pairing"):
                entry.publish_then_infer(object(),root,[],dict(paired=False),root,0)
            spawn.assert_not_called()
            proc = spawn.return_value.Process.return_value
            proc.exitcode = 0
            proc.is_alive.return_value = False
            entry.publish_then_infer(object(),root,[],dict(paired=True),root,0)
            proc.start.assert_called_once()
            self.assertEqual(upload.call_count,4)
