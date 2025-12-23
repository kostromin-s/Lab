import hashlib
import json
import logging
import os
import os.path as osp
import sys
import warnings

import datasets
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from torch.utils import data as torch_data
from torch_geometric.data import InMemoryDataset, makedirs
from torch_geometric.data.dataset import _repr, files_exist

from gfmrag.datasets.kg_dataset import KGDataset
from gfmrag.text_emb_models import BaseTextEmbModel
from gfmrag.utils import get_rank, is_main_process, synchronize
from gfmrag.utils.qa_utils import entities_to_mask
from tqdm import tqdm

logger = logging.getLogger(__name__)


class QADataset(InMemoryDataset):
    def __init__(self, root: str, data_name: str, text_emb_model_cfgs: DictConfig, force_rebuild: bool = False):
        self.name = data_name
        self.force_rebuild = force_rebuild
        self.text_emb_model_cfgs = text_emb_model_cfgs
        self.fingerprint = hashlib.md5(
            json.dumps(OmegaConf.to_container(text_emb_model_cfgs, resolve=True)).encode()
        ).hexdigest()
        self.kg = KGDataset(root, data_name, text_emb_model_cfgs, force_rebuild)[0]
        self.rel_emb_dim = self.kg.rel_emb.shape[-1]
        super().__init__(root, None, None)
        self.data = torch.load(self.processed_paths[0], weights_only=False)
        self.load_property()

    def __repr__(self) -> str:
        return f"{self.name}()"

    @property
    def raw_file_names(self) -> list:
        return ["train.json", "test.json"]

    @property
    def raw_dir(self) -> str:
        return os.path.join(str(self.root), str(self.name), "processed", "stage1")

    @property
    def processed_dir(self) -> str:
        return os.path.join(str(self.root), str(self.name), "processed", "stage2", self.fingerprint)

    @property
    def processed_file_names(self) -> str:
        return "qa_data.pt"

    def load_property(self) -> None:
        with open(os.path.join(self.processed_dir, "ent2id.json"), encoding="utf-8") as fin:
            self.ent2id = json.load(fin)
        with open(os.path.join(self.processed_dir, "rel2id.json"), encoding="utf-8") as fin:
            self.rel2id = json.load(fin)
        with open(os.path.join(str(self.root), str(self.name), "raw", "dataset_corpus.json"), encoding="utf-8") as fin:
            self.doc = json.load(fin)
        with open(os.path.join(self.raw_dir, "document2entities.json"), encoding="utf-8") as fin:
            self.doc2entities = json.load(fin)
        if os.path.exists(os.path.join(self.raw_dir, "train.json")):
            with open(os.path.join(self.raw_dir, "train.json"), encoding="utf-8") as fin:
                self.raw_train_data = json.load(fin)
        else:
            self.raw_train_data = []
        if os.path.exists(os.path.join(self.raw_dir, "test.json")):
            with open(os.path.join(self.raw_dir, "test.json"), encoding="utf-8") as fin:
                self.raw_test_data = json.load(fin)
        else:
            self.raw_test_data = []

        self.ent2docs = torch.load(os.path.join(self.processed_dir, "ent2doc.pt"), weights_only=False)
        self.id2doc = {i: doc for i, doc in enumerate(self.doc2entities)}

    def _process(self) -> None:
        if is_main_process():
            logger.info(f"Processing QA dataset {self.name} at rank {get_rank()}")
            f = osp.join(self.processed_dir, "pre_transform.pt")
            if osp.exists(f) and torch.load(f, weights_only=False) != _repr(self.pre_transform):
                warnings.warn("Pre-transform changed. Delete processed_dir to apply.", stacklevel=1)
            f = osp.join(self.processed_dir, "pre_filter.pt")
            if osp.exists(f) and torch.load(f, weights_only=False) != _repr(self.pre_filter):
                warnings.warn("Pre-filter changed. Delete processed_dir to apply.", stacklevel=1)

            if self.force_rebuild or not files_exist(self.processed_paths):
                if self.log and "pytest" not in sys.modules:
                    print("Processing...", file=sys.stderr)
                makedirs(self.processed_dir)
                self.process()
                torch.save(_repr(self.pre_transform), osp.join(self.processed_dir, "pre_transform.pt"))
                torch.save(_repr(self.pre_filter), osp.join(self.processed_dir, "pre_filter.pt"))
                if self.log and "pytest" not in sys.modules:
                    print("Done!", file=sys.stderr)
        else:
            logger.info(f"Rank [{get_rank()}]: Waiting for main process to finish QA dataset {self.name}")
        synchronize()

    def process(self) -> None:
        with open(os.path.join(self.processed_dir, "ent2id.json"), encoding="utf-8") as fin:
            self.ent2id = json.load(fin)
        with open(os.path.join(self.processed_dir, "rel2id.json"), encoding="utf-8") as fin:
            self.rel2id = json.load(fin)
        with open(os.path.join(self.raw_dir, "document2entities.json"), encoding="utf-8") as fin:
            self.doc2entities = json.load(fin)

        num_nodes = self.kg.num_nodes
        doc2id = {doc: i for i, doc in enumerate(self.doc2entities)}
        n_docs = len(self.doc2entities)

        doc2ent = torch.zeros((n_docs, num_nodes))
        for doc, entities in self.doc2entities.items():
            entity_ids = [self.ent2id[ent] for ent in entities if ent in self.ent2id]
            doc2ent[doc2id[doc], entity_ids] = 1
        ent2doc = doc2ent.T.to_sparse()
        torch.save(ent2doc, os.path.join(self.processed_dir, "ent2doc.pt"))

        os.makedirs(os.path.join(self.processed_dir, "masks"), exist_ok=True)

        sample_id = []
        questions = []
        valid_indices = []
        num_samples = []

        for path in self.raw_paths:
            if not os.path.exists(path):
                num_samples.append(0)
                continue
            num_sample = 0
            with open(path, encoding="utf-8") as fin:
                data = json.load(fin)
                for index, item in enumerate(data):
                    question_entities = [self.ent2id[x] for x in item["question_entities"] if x in self.ent2id]
                    supporting_entities = [self.ent2id[x] for x in item["supporting_entities"] if x in self.ent2id]
                    supporting_docs = [doc2id[doc] for doc in item["supporting_facts"] if doc in doc2id]

                    if any(len(x) == 0 for x in [question_entities, supporting_entities, supporting_docs]):
                        continue

                    sample_id.append(index)
                    valid_indices.append(index)
                    questions.append(item["question"])

                    torch.save(entities_to_mask(question_entities, num_nodes), osp.join(self.processed_dir, "masks", f"q_mask_{index}.pt"))
                    torch.save(entities_to_mask(supporting_entities, num_nodes), osp.join(self.processed_dir, "masks", f"sup_ent_mask_{index}.pt"))
                    torch.save(entities_to_mask(supporting_docs, n_docs), osp.join(self.processed_dir, "masks", f"sup_doc_mask_{index}.pt"))

                    num_sample += 1
            num_samples.append(num_sample)

        logger.info("Generating question embeddings")
        batch_size = 64
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        text_emb_model = instantiate(self.text_emb_model_cfgs)

        question_embeddings = []
        for i in tqdm(range(0, len(questions), batch_size), desc="Encoding batches"):
            batch_q = questions[i:i + batch_size]
            with torch.no_grad():
                batch_emb = text_emb_model.encode(batch_q, is_query=True).to(device)
            question_embeddings.append(batch_emb.cpu())
        question_embeddings = torch.cat(question_embeddings, dim=0)

        CHUNK_SIZE = 1000
        all_splits = []
        for chunk_start in range(0, len(valid_indices), CHUNK_SIZE):
            chunk_end = min(chunk_start + CHUNK_SIZE, len(valid_indices))
            chunk_indices = valid_indices[chunk_start:chunk_end]

            chunk_q_embeds = question_embeddings[chunk_start:chunk_end]
            chunk_q_mask = []
            chunk_sup_ent_mask = []
            chunk_sup_doc_mask = []
            chunk_sample_id = []

            for i, index in enumerate(chunk_indices):
                chunk_q_mask.append(torch.load(osp.join(self.processed_dir, "masks", f"q_mask_{index}.pt")))
                chunk_sup_ent_mask.append(torch.load(osp.join(self.processed_dir, "masks", f"sup_ent_mask_{index}.pt")))
                chunk_sup_doc_mask.append(torch.load(osp.join(self.processed_dir, "masks", f"sup_doc_mask_{index}.pt")))
                chunk_sample_id.append(sample_id[chunk_start + i])

            chunk_dataset = datasets.Dataset.from_dict({
                "question_embeddings": chunk_q_embeds,
                "question_entities_masks": torch.stack(chunk_q_mask),
                "supporting_entities_masks": torch.stack(chunk_sup_ent_mask),
                "supporting_docs_masks": torch.stack(chunk_sup_doc_mask),
                "sample_id": torch.tensor(chunk_sample_id, dtype=torch.long),
            }).with_format("torch")

            chunk_subset = torch_data.Subset(chunk_dataset, list(range(len(chunk_dataset))))
            torch.save(chunk_subset, osp.join(self.processed_dir, f"split_{i}.pt"))

        # torch.save(all_splits, self.processed_paths[0])

        with open(self.processed_dir + "/text_emb_model_cfgs.json", "w", encoding="utf-8") as f:
            json.dump(OmegaConf.to_container(self.text_emb_model_cfgs), f, indent=4, ensure_ascii=False)
