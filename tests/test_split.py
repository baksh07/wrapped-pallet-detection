import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from benchmark import MODEL_COST, split_jobs


def cost(bucket):
    return sum(MODEL_COST.get(m, 2) for m, _, _ in bucket)


def test_single_model_uses_both_gpus():
    jobs = [("yolo-world-v2-s", p, None) for p in "abcd"]
    assert [len(b) for b in split_jobs(jobs, 2)] == [2, 2]


def test_full_run_is_balanced_and_complete():
    jobs = [(m, p, None) for m in MODEL_COST for p in "abcd"]
    buckets = split_jobs(jobs, 2)
    assert sorted(j for b in buckets for j in b) == sorted(jobs)
    assert abs(cost(buckets[0]) - cost(buckets[1])) <= max(MODEL_COST.values())


def test_jobs_grouped_by_model_inside_a_bucket():
    jobs = [(m, p, None) for m in MODEL_COST for p in "abcd"]
    for b in split_jobs(jobs, 2):
        models = [j[0] for j in b]
        assert models == sorted(models)
