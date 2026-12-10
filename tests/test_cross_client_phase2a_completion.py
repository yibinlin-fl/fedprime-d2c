from unittest import TestCase

import numpy as np
import torch
import torch.nn.functional as F
from threadpoolctl import threadpool_limits

from experiments.tf_saci.cross_client_p1_models import projected_scores
from experiments.tf_saci.cross_client_phase2a import class_graph, edge_differences
from experiments.tf_saci.cross_client_phase2a_bias import CAP, apply_scale, assert_bias, center_supported, match_rms, rms, verify_cache
from experiments.tf_saci.cross_client_phase2a_train import Phase2Data, private_objective
from experiments.tf_saci.ssa import ssa_loss
from fedprime.methods.local_rahfl import train_local_augmix_dcl_epoch


class FixedEvidence:
    def __init__(self, value):
        self.value=value
        self.classes=np.arange(10)

    def evidence(self,x):
        return self.value.copy()


def bias_fixture():
    support=np.ones((5,10),bool)
    support[:,9]=False
    labels=np.array([0,1,9,3,4])
    raw=np.tile(np.arange(10,dtype=float),(5,1))
    raw[1,0]=200
    return raw,support,labels


class ProjectionParityTest(TestCase):
    def test_complete_graph_matches_actual_phase1_t1(self):
        rng=np.random.default_rng(51)
        values=tuple(rng.normal(size=(22,10)) for _ in range(4))
        models=[FixedEvidence(v) for v in values]
        graph=class_graph(np.full((4,10),20),0)
        plan={"clique":tuple(range(10)),"peers_by_pair":dict(zip(graph.edges,graph.peers,strict=True)),
              "permutations":{c:{k:k for k in range(10)} for c in range(1,4)}}
        prior,*_=projected_scores((models,models),np.empty((22,20)),0,plan)
        now=graph.project(edge_differences(graph,values))
        np.testing.assert_allclose(now,prior["T1"],atol=1e-12,rtol=0)

    def test_incomplete_graph_is_equivariant_to_global_class_order(self):
        counts=np.array([[20,20,20],[20,20,19],[19,20,20],[20,20,20]])
        args=tuple(np.random.default_rng(1+i).normal(size=(8,3)) for i in range(4))
        order=[2,0,1]
        g=class_graph(counts,0)
        h=class_graph(counts[:,order],0)
        direct=g.project(edge_differences(g,args))
        moved=h.project(edge_differences(h,tuple(v[:,order] for v in args)))
        np.testing.assert_allclose(direct[:,order],moved,atol=1e-12,rtol=0)


class BiasConstraintTest(TestCase):
    def test_supported_center_cap_rms_and_fallback(self):
        raw,support,labels=bias_fixture()
        centered=center_supported(raw,support,labels)
        np.testing.assert_array_equal(centered[2],np.zeros(10))
        np.testing.assert_array_equal(centered[:,9],np.zeros(5))
        raw[:,9]+=1000
        np.testing.assert_array_equal(centered,center_supported(raw,support,labels))
        b,scale,feasible=match_rms(centered,1.)
        self.assertGreater(feasible,1.)
        self.assertAlmostEqual(rms(b),1.,places=12)
        self.assertLessEqual(np.max(abs(b)),CAP)
        assert_bias(b,support,labels,1.)
        np.testing.assert_array_equal(b,apply_scale(centered,scale))
        np.testing.assert_array_equal(b,match_rms(centered,1.)[0])

    def test_invalid_values_or_unattainable_target_fail(self):
        raw,support,labels=bias_fixture()
        for value in (np.nan,np.inf):
            broken=raw.copy()
            broken[1,1]=value
            with self.assertRaisesRegex(ValueError,"Invalid raw"):
                center_supported(broken,support,labels)
        cent=center_supported(raw,support,labels)
        with self.assertRaisesRegex(ValueError,"infeasible"):
            match_rms(cent,CAP)
        b,*_=match_rms(cent,1.)
        b[1,9]=0.01
        with self.assertRaisesRegex(ValueError,"strict support"):
            assert_bias(b,support,labels)

    def test_cache_requires_exact_row_order_source_and_label(self):
        raw,support,labels=bias_fixture()
        b,*_=match_rms(center_supported(raw,support,labels),1.)
        ids=np.arange(5)*2
        c=dict(arm=np.asarray("m1"),client_id=np.asarray(1),sample_ids=ids,source_ids=ids+1500,labels=labels,
               fold=np.arange(5),active=support,bias=b,target_rms=np.asarray(1.),
               contract_sha256=np.asarray("c"),input_fingerprints_sha256=np.asarray("f"))
        kw=dict(arm="m1",client=1,sample_ids=ids,source_ids=ids+1500,labels=labels,
                contract_sha="c",input_fingerprints_sha="f")
        verify_cache(c,**kw)
        for key in ("sample_ids","source_ids","labels"):
            with self.assertRaisesRegex(ValueError,key):
                verify_cache(c,**{**kw,key:kw[key][::-1]})


class PoeGradientTest(TestCase):
    def test_signed_bias_gradient_matches_analytic_and_is_detached(self):
        z=torch.linspace(-.3,.6,20,dtype=torch.float64).reshape(2,10).requires_grad_()
        y=torch.tensor([0,9])
        b=torch.tensor([[1.,-1.,0.,0.,0.,0.,0.,0.,0.,0.],[0.]*10],dtype=torch.float64,requires_grad=True)
        ce=F.cross_entropy(z,y)
        torch.testing.assert_close(ssa_loss(z,y,b,strength=0),ce,rtol=0,atol=0)
        torch.testing.assert_close(ssa_loss(z,y,torch.zeros_like(b),strength=.5),ce,rtol=0,atol=0)
        g=torch.autograd.grad(ssa_loss(z,y,b,strength=.5),z)[0]
        correct=F.one_hot(y,10)
        expected=((z+.5*b.detach()).softmax(1)-correct)/2
        ref=(z.softmax(1)-correct)/2
        torch.testing.assert_close(g,expected,rtol=1e-14,atol=1e-14)
        torch.testing.assert_close(g[1],ref[1],rtol=1e-14,atol=1e-14)
        self.assertIsNone(b.grad)
        detached=torch.autograd.grad(ssa_loss(z,y,b,strength=.5),(z,b),allow_unused=True)[1]
        self.assertIsNone(detached)
        self.assertEqual(float(b.detach()[0,9]),0.)
        self.assertGreater(abs(float((g[0,9]-ref[0,9]).detach())),1e-4)

    def test_same_rms_leaves_different_gradients(self):
        rng=np.random.default_rng(66)
        _,mask,y=bias_fixture()
        b=[match_rms(center_supported(rng.normal(size=(5,10)),mask,y),1.)[0] for _ in range(2)]
        z=torch.zeros((5,10),dtype=torch.float64,requires_grad=True)
        gradients=[torch.autograd.grad(ssa_loss(z,torch.as_tensor(y),torch.as_tensor(a),strength=.5),z)[0] for a in b]
        self.assertAlmostEqual(rms(b[0]),rms(b[1]))
        self.assertTrue(torch.equal(gradients[0][2],gradients[1][2]))
        self.assertGreater(float((gradients[0]-gradients[1]).norm()),.01)


class PrivateHookIntegrationTest(TestCase):
    def test_plain_forward_backward_and_prefetch_budget_using_real_local_epoch(self):
        torch.set_num_threads(1)
        with threadpool_limits(limits=1):
            y=torch.tensor([0,1])
            x=torch.zeros((2,10))
            idn=(torch.tensor([10,11]),torch.tensor([100,101]))
            cls=np.array([0,1])
            selected=dict(sample_ids=np.array([10,11]),source_ids=np.array([100,101]),labels=cls,
                          bias=np.tile(np.linspace(-1.,1.,10),(2,1)))
            neg=(idn[0],idn[1]+1)
            with self.assertRaisesRegex(ValueError,"unexpected private"):
                private_objective(x,y,neg,selected)

            class ToyLogits(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.logits=torch.nn.Parameter(torch.zeros(10))
                    self.calls=0

                def forward(self, samples):
                    self.calls+=1
                    return samples+self.logits

            receipts=[]
            for arm in ("erm","m1","m2"):
                model=ToyLogits()
                optimizer=torch.optim.SGD(model.parameters(),lr=0)
                updates=[]
                optimizer.register_step_post_hook(lambda *_: updates.append(1))
                data=Phase2Data.__new__(Phase2Data)
                data.loss_rows,data.backward_calls,data.tables={},{},{0:selected}
                hook=data.task_loss(0,0) if arm!="erm" else None
                items=(x,y,idn) if hook else (x,y)
                fetched=[]
                def batches():
                    for i in range(3):
                        fetched.append(i)
                        yield items
                train_local_augmix_dcl_epoch(model,batches(),optimizer,torch.device("cpu"),
                                             cl_module="none",max_batches=2,task_loss_fn=hook)
                receipts.append((model.calls,len(updates),len(fetched),data.backward_calls.get(0,2)))
                torch.testing.assert_close(model(x),x,rtol=0,atol=0)
            self.assertEqual(receipts,[(2,2,3,2)]*3)
