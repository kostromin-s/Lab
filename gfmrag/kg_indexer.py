import json
import logging
import os

from omegaconf import DictConfig

from .kg_construction import BaseKGConstructor, BaseQAConstructor
from .kg_construction.utils import KG_DELIMITER

logger = logging.getLogger(__name__)


class KGIndexer:
    """
    Trình đánh chỉ mục Knowledge Graph (KGIndexer).

    Lớp này đảm nhiệm quá trình xây dựng đồ thị tri thức (KG), ánh xạ thực thể – tài liệu,
    và xử lý dữ liệu huấn luyện/kiểm thử từ file JSON thô sang định dạng chuẩn.

    Thuộc tính:
        kg_constructor (BaseKGConstructor): Đối tượng chịu trách nhiệm xây dựng KG.
        qa_constructor (BaseQAConstructor): Đối tượng chuẩn bị dữ liệu QA từ tập thô.
    """

    DELIMITER = KG_DELIMITER  # Ký tự phân tách triple trong file KG

    def __init__(
        self, kg_constructor: BaseKGConstructor, qa_constructor: BaseQAConstructor
    ) -> None:
        self.kg_constructor = kg_constructor
        self.qa_constructor = qa_constructor

    def index_data(self, dataset_cfg: DictConfig) -> None:
        """
        Tiến hành đánh chỉ mục toàn bộ dữ liệu: tạo KG, ánh xạ document-entity,
        và xử lý dữ liệu huấn luyện – kiểm thử.

        Tham số:
            dataset_cfg (DictConfig): Cấu hình dữ liệu, bao gồm root path và tên bộ dữ liệu.
        """

        root = dataset_cfg.root
        data_name = dataset_cfg.data_name
        raw_data_dir = os.path.join(root, data_name, "raw")
        prosessed_data_dir = os.path.join(root, data_name, "processed", "stage1")

        if not os.path.exists(prosessed_data_dir):
            os.makedirs(prosessed_data_dir)

        # Bước 1: Tạo KG nếu chưa có
        if not os.path.exists(os.path.join(prosessed_data_dir, "kg.txt")):
            logger.info("Stage1: Khởi tạo đồ thị tri thức (KG)")
            kg = self.kg_constructor.create_kg(root, data_name)
            with open(os.path.join(prosessed_data_dir, "kg.txt"), "w", encoding="utf-8") as f:
                for triple in kg:
                    f.write(self.DELIMITER.join(triple) + "\n")

        # Bước 2: Tạo ánh xạ document → entities nếu chưa tồn tại
        if not os.path.exists(os.path.join(prosessed_data_dir, "document2entities.json")):
            logger.info("Stage1: Trích xuất ánh xạ document → entities")
            doc2entities = self.kg_constructor.get_document2entities(root, data_name)
            with open(
                os.path.join(prosessed_data_dir, "document2entities.json"),
                "w",
                encoding="utf-8"
            ) as f:
                json.dump(doc2entities, f, indent=4, ensure_ascii=False)

        # Bước 3: Chuẩn bị dữ liệu huấn luyện nếu chưa có
        if os.path.exists(
            os.path.join(raw_data_dir, "train.json")
        ) and not os.path.exists(os.path.join(prosessed_data_dir, "train.json")):
            logger.info(f"Đang xử lý file huấn luyện: {os.path.join(raw_data_dir, 'train.json')}")
            train_data = self.qa_constructor.prepare_data(root, data_name, "train.json")
            with open(os.path.join(prosessed_data_dir, "train.json"), "w", encoding="utf-8") as f:
                json.dump(train_data, f, indent=4, ensure_ascii=False)

        # Bước 4: Chuẩn bị dữ liệu kiểm thử nếu chưa có
        if os.path.exists(
            os.path.join(raw_data_dir, "test.json")
        ) and not os.path.exists(os.path.join(prosessed_data_dir, "test.json")):
            logger.info(f"Đang xử lý file kiểm thử: {os.path.join(raw_data_dir, 'test.json')}")
            test_data = self.qa_constructor.prepare_data(root, data_name, "test.json")
            with open(os.path.join(prosessed_data_dir, "test.json"), "w",  encoding="utf-8") as f:
                json.dump(test_data, f, indent=4, ensure_ascii=False)
