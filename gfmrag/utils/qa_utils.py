# mypy: ignore-errors

import torch
from torch import distributed as dist

from gfmrag.ultra import variadic


class DocumentRetriever:
    """
    Trả về các tài liệu dựa trên xếp hạng tài liệu.
    """

    def __init__(self, docs: dict, id2doc: dict) -> None:
        self.docs = docs
        self.id2doc = id2doc

    def __call__(self, doc_ranking: torch.Tensor, top_k: int = 1) -> list:
        # Lấy top_k tài liệu có điểm cao nhất
        top_k_docs = doc_ranking.topk(top_k).indices
        norm_doc_scors = mini_max_scale(doc_ranking)
        return [
            {
                "title": self.id2doc[doc.item()],
                "content": self.docs[self.id2doc[doc.item()]],
                "score": doc_ranking[doc].item(),
                "norm_score": norm_doc_scors[doc].item(),
            }
            for doc in top_k_docs
        ]


def mini_max_scale(tensor):
    # Chuẩn hóa giá trị về khoảng [0, 1] theo min-max
    return (tensor - tensor.min()) / (tensor.max() - tensor.min())


def entities_to_mask(entities, num_nodes):
    # Trả về một mặt nạ nhị phân với các vị trí entity được đánh dấu True
    mask = torch.zeros(num_nodes, dtype=torch.bool)
    mask[entities] = 1
    return mask


def evaluate(pred, target, metrics):
    """
    Tính toán các chỉ số đánh giá (mrr, recall@k, hits@k, mape) từ kết quả mô hình.
    """
    ranking, num_pred = pred
    answer_ranking, num_hard = target

    metric = {}
    for _metric in metrics:
        if _metric == "mrr":
            answer_score = 1 / ranking.float()
            query_score = variadic.variadic_mean(answer_score, num_hard)
        elif _metric.startswith("recall@"):
            threshold = int(_metric[7:])
            answer_score = (ranking <= threshold).float()
            query_score = (
                variadic.variadic_sum(answer_score, num_hard) / num_hard.float()
            )
        elif _metric.startswith("hits@"):
            threshold = int(_metric[5:])
            answer_score = (ranking <= threshold).float()
            query_score = variadic.variadic_mean(answer_score, num_hard)
        elif _metric == "mape":
            query_score = (num_pred - num_hard).abs() / (num_hard).float()
        else:
            raise ValueError(f"Không hỗ trợ chỉ số đánh giá `{_metric}`")

        score = query_score.mean()
        name = _metric
        metric[name] = score.item()

    return metric


def gather_results(pred, target, rank, world_size, device):
    """
    Gộp kết quả đánh giá từ nhiều GPU (hoặc tiến trình phân tán).

    Nếu chỉ dùng 1 GPU thì không làm gì đặc biệt.
    """
    ranking, num_pred = pred
    answer_ranking, num_target = target

    # Khởi tạo các tensor chứa kích thước dữ liệu từ các GPU
    all_size_r = torch.zeros(world_size, dtype=torch.long, device=device)
    all_size_ar = torch.zeros(world_size, dtype=torch.long, device=device)
    all_size_p = torch.zeros(world_size, dtype=torch.long, device=device)

    all_size_r[rank] = len(ranking)
    all_size_ar[rank] = len(answer_ranking)
    all_size_p[rank] = len(num_pred)

    # Tổng hợp kích thước từ tất cả các GPU
    if world_size > 1:
        dist.all_reduce(all_size_r, op=dist.ReduceOp.SUM)
        dist.all_reduce(all_size_ar, op=dist.ReduceOp.SUM)
        dist.all_reduce(all_size_p, op=dist.ReduceOp.SUM)

    # Tính chỉ số cộng dồn để chia vùng ghi dữ liệu
    cum_size_r = all_size_r.cumsum(0)
    cum_size_ar = all_size_ar.cumsum(0)
    cum_size_p = all_size_p.cumsum(0)

    # Khởi tạo vùng bộ nhớ chung
    all_ranking = torch.zeros(all_size_r.sum(), dtype=torch.long, device=device)
    all_num_pred = torch.zeros(all_size_p.sum(), dtype=torch.long, device=device)
    all_answer_ranking = torch.zeros(all_size_ar.sum(), dtype=torch.long, device=device)
    all_num_target = torch.zeros(all_size_p.sum(), dtype=torch.long, device=device)

    # Ghi dữ liệu của tiến trình hiện tại vào đúng vùng
    all_ranking[cum_size_r[rank] - all_size_r[rank]: cum_size_r[rank]] = ranking
    all_num_pred[cum_size_p[rank] - all_size_p[rank]: cum_size_p[rank]] = num_pred
    all_answer_ranking[cum_size_ar[rank] - all_size_ar[rank]: cum_size_ar[rank]] = answer_ranking
    all_num_target[cum_size_p[rank] - all_size_p[rank]: cum_size_p[rank]] = num_target

    # Tổng hợp toàn bộ dữ liệu nếu chạy đa GPU
    if world_size > 1:
        dist.all_reduce(all_ranking, op=dist.ReduceOp.SUM)
        dist.all_reduce(all_num_pred, op=dist.ReduceOp.SUM)
        dist.all_reduce(all_answer_ranking, op=dist.ReduceOp.SUM)
        dist.all_reduce(all_num_target, op=dist.ReduceOp.SUM)

    return (all_ranking.cpu(), all_num_pred.cpu()), (all_answer_ranking.cpu(), all_num_target.cpu())


def batch_evaluate(pred, target, limit_nodes=None):
    """
    Thực hiện đánh giá xếp hạng trên toàn bộ batch.

    Nếu cung cấp `limit_nodes`, sẽ lọc ra các node không cần thiết.
    """
    num_target = target.sum(dim=-1)
    answer2query = torch.repeat_interleave(num_target)
    num_entity = pred.shape[-1]

    # Một số dataset inductive có thể có số node thực tế ít hơn graph node → cần mask
    if limit_nodes is not None:
        # Tạo mặt nạ để giữ lại các node cần đánh giá
        keep_mask = torch.zeros(num_entity, dtype=torch.bool, device=limit_nodes.device)
        keep_mask[limit_nodes] = 1
        pred[:, ~keep_mask] = float("-inf")

    order = pred.argsort(dim=-1, descending=True)
    range = torch.arange(num_entity, device=pred.device)

    # Xác định thứ hạng của tất cả entity
    ranking = variadic.native_scatter(
        range.expand_as(order), order, dim=-1, reduce="sum"
    )

    target_ranking = ranking[target]
    order_among_answer = variadic.variadic_sort(target_ranking, num_target)[1]
    order_among_answer = order_among_answer + (
        num_target.cumsum(0) - num_target
    )[answer2query]

    ranking_among_answer = variadic.native_scatter(
        variadic.variadic_arange(num_target), order_among_answer, reduce="sum"
    )

    # Thứ hạng được lọc
    ranking = target_ranking - ranking_among_answer + 1

    ends = num_target.cumsum(0)
    starts = ends - num_target
    hard_mask = variadic.multi_slice_mask(starts, ends, ends[-1])
    ranking = ranking[hard_mask]

    return ranking, target_ranking
