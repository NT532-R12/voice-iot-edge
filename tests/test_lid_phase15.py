import torch
from scripts.train_lid_finetune15 import masked_kd

def test_distillation_only_uses_correct_high_confidence_teacher():
    logits=torch.tensor([[0.,0.,0.,0.],[0.,0.,0.,0.],[0.,0.,0.,0.]],requires_grad=True)
    teacher=torch.tensor([[.9,.04,.03,.03],[.05,.9,.02,.03],[.4,.2,.2,.2]])
    labels=torch.tensor([0,0,0])
    loss,weight=masked_kd(logits,teacher,labels,2,.8)
    assert torch.equal(weight>0,torch.tensor([True,False,False]))
    loss.backward()
    assert logits.grad[0].abs().sum()>0
    assert logits.grad[1:].abs().sum()==0

def test_no_eligible_teacher_has_finite_zero_loss():
    logits=torch.zeros((1,4),requires_grad=True)
    loss,weight=masked_kd(logits,torch.tensor([[.7,.1,.1,.1]]),torch.tensor([0]),2,.8)
    assert loss.item()==0 and weight.item()==0
    loss.backward()
    assert logits.grad.abs().sum()==0
