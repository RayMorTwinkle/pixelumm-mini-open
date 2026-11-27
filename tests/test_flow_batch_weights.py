"""CPU tensor-only regression tests: no weights, tokenizer, network or training."""
import unittest
import torch
from pixelmini.flow import velocity_loss


class WeightedBatchLossTests(unittest.TestCase):
    def test_shared_weights_do_not_scale_loss_with_batch_size(self):
        pred=torch.ones(1,3,2)
        target=torch.zeros_like(pred)
        weights=torch.tensor([1.,.5,.5])
        one=velocity_loss(pred,target,target,torch.tensor([.5]),weights)
        four=velocity_loss(pred.repeat(4,1,1),target.repeat(4,1,1),
                           target.repeat(4,1,1),torch.full((4,),.5),weights)
        torch.testing.assert_close(one,torch.tensor(4.))
        torch.testing.assert_close(four,one)

    def test_shared_and_explicit_batched_weights_agree(self):
        pred=torch.tensor([[[1.],[2.]],[[3.],[4.]]])
        zero=torch.zeros_like(pred)
        shared=torch.tensor([1.,3.])
        actual=velocity_loss(pred,zero,zero,torch.ones(2),shared)
        explicit=velocity_loss(pred,zero,zero,torch.ones(2),shared.expand(2,-1))
        torch.testing.assert_close(actual,torch.tensor(8.75))
        torch.testing.assert_close(actual,explicit)

    def test_distinct_per_batch_weights_preserved(self):
        pred=torch.tensor([[[1.],[2.]],[[3.],[4.]]])
        zero=torch.zeros_like(pred)
        weights=torch.tensor([[1.,0.],[0.,2.]])
        result=velocity_loss(pred,zero,zero,torch.ones(2),weights)
        torch.testing.assert_close(result,torch.tensor(11.))

    def test_duplicate_batch_does_not_amplify_parameter_gradient(self):
        grads=[]
        for batch in [1,4]:
            parameter=torch.tensor(2.,requires_grad=True)
            pred=parameter.expand(batch,3,2)
            zero=torch.zeros_like(pred)
            loss=velocity_loss(pred,zero,zero,torch.ones(batch),torch.ones(3))
            loss.backward()
            grads.append(parameter.grad)
        torch.testing.assert_close(grads[0],torch.tensor(4.))
        torch.testing.assert_close(grads[1],grads[0])


if __name__=='__main__': unittest.main()
