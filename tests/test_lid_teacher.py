import torch
from scripts.evaluate_ecapa_teacher import aggregate


def test_teacher_probabilities_are_grouped_in_student_order():
    labels = {0: 'vi: Vietnamese', 1: 'fr: French', 2: 'en: English', 3: 'ja: Japanese', 4: 'de: German'}
    source = torch.tensor([[.1, .2, .3, .15, .25]])
    output = aggregate(source.log(), labels)
    assert torch.allclose(output, torch.tensor([[.3, .15, .1, .45]]), atol=1e-6)


def test_temperature_distillation_is_finite_for_zero_posterior():
    p = torch.tensor([[0., .5, .5, 0.]])
    target = torch.softmax(torch.log(p.clamp_min(1e-9))/2, dim=-1)
    assert torch.isfinite(target).all()
    assert torch.allclose(target.sum(-1), torch.ones(1))
