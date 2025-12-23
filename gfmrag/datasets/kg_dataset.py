import hashlib
import json
import logging
import os
import os.path as osp
import sys
import warnings
from tqdm import tqdm
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from torch_geometric.data import Data, InMemoryDataset, makedirs
from torch_geometric.data.dataset import _repr, files_exist

from gfmrag.kg_construction.utils import KG_DELIMITER
from gfmrag.text_emb_models import BaseTextEmbModel
from gfmrag.ultra.tasks import build_relation_graph
from gfmrag.utils import get_rank, is_main_process, synchronize

logger = logging.getLogger(__name__)


class KGDataset(InMemoryDataset):
    """Lớp Dataset dùng để xử lý và quản lý dữ liệu Đồ thị Tri thức (KG).

    Lớp này kế thừa từ InMemoryDataset để xử lý dữ liệu đồ thị tri thức, bao gồm các bộ ba thực thể-quan hệ-thực thể,
    và hỗ trợ xử lý cả các quan hệ thuận và nghịch.

    Tham số:
        root (str): Thư mục gốc lưu dataset.
        data_name (str): Tên của dataset.
        text_emb_model_cfgs (DictConfig): Cấu hình cho mô hình nhúng văn bản.
        force_rebuild (bool, optional): Có ép xây dựng lại dữ liệu đã xử lý hay không. Mặc định là False.
        **kwargs (str): Các tham số bổ sung.
    """

    delimiter = KG_DELIMITER

    def __init__(
        self,
        root: str,
        data_name: str,
        text_emb_model_cfgs: DictConfig,
        force_rebuild: bool = False,
        **kwargs: str,
    ) -> None:
        self.name = data_name
        self.force_rebuild = force_rebuild
        self.fingerprint = hashlib.md5(
            json.dumps(OmegaConf.to_container(text_emb_model_cfgs, resolve=True)).encode()
        ).hexdigest()
        self.text_emb_model_cfgs = text_emb_model_cfgs
        super().__init__(root, None, None)
        self.data, self.slices = torch.load(self.processed_paths[0], weights_only=False)

    @property
    def raw_file_names(self) -> list:
        return ["kg.txt"]

    def load_file(self, triplet_file: str, inv_entity_vocab: dict, inv_rel_vocab: dict) -> dict:
        """Tải file chứa các bộ ba đồ thị tri thức và xử lý thành dữ liệu."""
        triplets = []
        entity_cnt, rel_cnt = len(inv_entity_vocab), len(inv_rel_vocab)

        with open(triplet_file, encoding="utf-8") as fin:
            for line in fin:
                try:
                    u, r, v = (
                        line.split() if self.delimiter is None else line.strip().split(self.delimiter)
                    )
                except Exception as e:
                    logger.error(f"Lỗi khi xử lý dòng: {line}, {e}, bỏ qua dòng này.")
                    continue
                if u not in inv_entity_vocab:
                    inv_entity_vocab[u] = entity_cnt
                    entity_cnt += 1
                if v not in inv_entity_vocab:
                    inv_entity_vocab[v] = entity_cnt
                    entity_cnt += 1
                if r not in inv_rel_vocab:
                    inv_rel_vocab[r] = rel_cnt
                    rel_cnt += 1
                u, r, v = inv_entity_vocab[u], inv_rel_vocab[r], inv_entity_vocab[v]
                triplets.append((u, v, r))

        return {
            "triplets": triplets,
            "num_node": len(inv_entity_vocab),
            "num_relation": rel_cnt,
            "inv_entity_vocab": inv_entity_vocab,
            "inv_rel_vocab": inv_rel_vocab,
        }

    def _process(self) -> None:
        if is_main_process():
            logger.info(f"Đang xử lý dữ liệu KG {self.name} tại rank {get_rank()}")
            f = osp.join(self.processed_dir, "pre_transform.pt")
            if osp.exists(f) and torch.load(f, weights_only=False) != _repr(self.pre_transform):
                warnings.warn(
                    f"`pre_transform` khác với phiên bản đã xử lý trước. Nếu muốn dùng kỹ thuật mới, hãy xóa thư mục '{self.processed_dir}' trước.",
                    stacklevel=1,
                )

            f = osp.join(self.processed_dir, "pre_filter.pt")
            if osp.exists(f) and torch.load(f, weights_only=False) != _repr(self.pre_filter):
                warnings.warn(
                    f"`pre_filter` khác với phiên bản đã xử lý trước. Nếu muốn dùng kỹ thuật mới, hãy xóa thư mục '{self.processed_dir}' trước.",
                    stacklevel=1,
                )

            if self.force_rebuild or not files_exist(self.processed_paths):
                if self.log and "pytest" not in sys.modules:
                    print("Đang xử lý dữ liệu...", file=sys.stderr)

                makedirs(self.processed_dir)
                self.process()

                torch.save(_repr(self.pre_transform), osp.join(self.processed_dir, "pre_transform.pt"))
                torch.save(_repr(self.pre_filter), osp.join(self.processed_dir, "pre_filter.pt"))

                if self.log and "pytest" not in sys.modules:
                    print("Hoàn tất xử lý!", file=sys.stderr)
        else:
            logger.info(f"Rank [{get_rank()}]: Đang đợi tiến trình chính xử lý dữ liệu KG {self.name}")
        synchronize()

    def process(self) -> None:
        """Xử lý toàn bộ dữ liệu KG bao gồm sinh nhúng, xây đồ thị và lưu vào file."""

        kg_file = self.raw_paths[0]
        kg_result = self.load_file(kg_file, inv_entity_vocab={}, inv_rel_vocab={})

        num_node = kg_result["num_node"]
        num_relations = kg_result["num_relation"]
        kg_triplets = kg_result["triplets"]

        train_target_edges = torch.tensor([[t[0], t[1]] for t in kg_triplets], dtype=torch.long).t()
        train_target_etypes = torch.tensor([t[2] for t in kg_triplets])

        # Thêm cạnh nghịch
        train_edges = torch.cat([train_target_edges, train_target_edges.flip(0)], dim=1)
        train_etypes = torch.cat([train_target_etypes, train_target_etypes + num_relations])

        with open(self.processed_dir + "/ent2id.json", "w", encoding="utf-8") as f:
            json.dump(kg_result["inv_entity_vocab"], f, ensure_ascii=False, indent=4)

        rel2id = kg_result["inv_rel_vocab"]
        id2rel = {v: k for k, v in rel2id.items()}

        for etype in train_etypes:
            if etype.item() >= num_relations:
                raw_etype = etype - num_relations
                raw_rel = id2rel[raw_etype.item()]
                rel2id["inverse_" + raw_rel] = etype.item()

        with open(self.processed_dir + "/rel2id.json", "w", encoding="utf-8") as f:
            json.dump(rel2id, f, ensure_ascii=False, indent=4)

        # Sinh vector nhúng cho quan hệ
        logger.info("Đang sinh vector nhúng cho các quan hệ")
        text_emb_model: BaseTextEmbModel = instantiate(self.text_emb_model_cfgs)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        rel_texts = list(rel2id.keys())
        batch_size = 64
        rel_emb_batches = []

        for i in tqdm(range(0, len(rel_texts), batch_size), desc="Đang mã hóa vector nhúng quan hệ"):
            batch_texts = rel_texts[i:i + batch_size]
            with torch.no_grad():
                batch_emb = text_emb_model.encode(batch_texts, is_query=False).to(device)
            rel_emb_batches.append(batch_emb.cpu())

        rel_emb = torch.cat(rel_emb_batches, dim=0)

        kg_data = Data(
            edge_index=train_edges,
            edge_type=train_etypes,
            num_nodes=num_node,
            target_edge_index=train_target_edges,
            target_edge_type=train_target_etypes,
            num_relations=num_relations * 2,
            rel_emb=rel_emb,
        )

        # Xây đồ thị quan hệ
        kg_data = build_relation_graph(kg_data)
        torch.save((self.collate([kg_data])), self.processed_paths[0])

        with open(self.processed_dir + "/text_emb_model_cfgs.json", "w", encoding="utf-8") as f:
            json.dump(OmegaConf.to_container(self.text_emb_model_cfgs), f, indent=4, ensure_ascii=False)

    def __repr__(self) -> str:
        return f"{self.name}()"

    @property
    def num_relations(self) -> int:
        return int(self.data.edge_type.max()) + 1

    @property
    def raw_dir(self) -> str:
        return os.path.join(str(self.root), str(self.name), "processed", "stage1")

    @property
    def processed_dir(self) -> str:
        return os.path.join(str(self.root), str(self.name), "processed", "stage2", self.fingerprint)

    @property
    def processed_file_names(self) -> str:
        return "data.pt"
