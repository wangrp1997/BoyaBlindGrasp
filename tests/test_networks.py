import pytest

torch = pytest.importorskip("torch")

from boya_blind_grasp.networks import Student, Teacher, decode_action, distillation_loss  # noqa: E402


def test_teacher_student_shapes_and_score_supervision():
    student = Student()
    teacher = Teacher(contact_links=21)
    action = student(torch.zeros(3, 160))
    teacher_action, value, ah, ch = teacher(torch.zeros(3, 2, 40), torch.zeros(3, 2, 46))
    assert action.shape == (3, 17)
    assert teacher_action.shape == (3, 2, 17)
    assert value.shape == (3, 2, 1)
    assert ah.shape == ch.shape == (1, 3, 256)
    decoded = decode_action(torch.zeros(3, 17), [[0, 1]] * 16)
    assert torch.all(decoded == 0.5)
    expected = torch.zeros_like(decoded)
    expected[:, -1] = 1
    loss = distillation_loss(decoded * 0, expected)
    assert loss.item() == pytest.approx(1 / 17)
