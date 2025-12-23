from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, HumanMessagePromptTemplate

# Ví dụ đoạn văn mẫu
one_shot_passage = """Radio City
Radio City là đài phát thanh FM tư nhân đầu tiên của Ấn Độ, bắt đầu hoạt động vào ngày 3 tháng 7 năm 2001.
Đài phát các bài hát bằng tiếng Hindi, tiếng Anh và các ngôn ngữ vùng miền khác.
Vào tháng 5 năm 2008, Radio City đã mở rộng sang lĩnh vực truyền thông mới với việc ra mắt cổng âm nhạc PlanetRadiocity.com, cung cấp tin tức âm nhạc, video, bài hát và các nội dung liên quan đến âm nhạc khác."""

one_shot_passage_entities = """{"named_entities":
    ["Radio City", "Ấn Độ", "3 tháng 7 năm 2001", "tiếng Hindi", "tiếng Anh", "tháng 5 năm 2008", "PlanetRadiocity.com"]
}
"""

# Prompt NER - Nhận diện thực thể có tên
ner_instruction = """Nhiệm vụ của bạn là trích xuất các thực thể có tên trong đoạn văn dưới đây.
Trả về kết quả dưới dạng danh sách JSON với key là \"named_entities\".
Chỉ trả về JSON hợp lệ, không thêm bất kỳ văn bản nào khác.
"""

ner_input_one_shot = f"""Đoạn văn:
```
{one_shot_passage}
```
"""

ner_output_one_shot = one_shot_passage_entities

ner_user_input = "Paragraph:```\n{user_input}\n```"
ner_prompts = ChatPromptTemplate.from_messages(
    [
        SystemMessage(ner_instruction),
        HumanMessage(ner_input_one_shot),
        AIMessage(ner_output_one_shot),
        HumanMessagePromptTemplate.from_template(ner_user_input),
    ]
)

# Prompt trích xuất quan hệ sau khi có thực thể
one_shot_passage_triples = """{"triples": [
    ["Radio City", "nằm ở", "Ấn Độ"],
    ["Radio City", "là", "đài phát thanh FM tư nhân"],
    ["Radio City", "bắt đầu hoạt động vào", "3 tháng 7 năm 2001"],
    ["Radio City", "phát nhạc bằng", "tiếng Hindi"],
    ["Radio City", "phát nhạc bằng", "tiếng Anh"],
    ["Radio City", "mở rộng sang", "truyền thông mới"],
    ["Radio City", "ra mắt", "PlanetRadiocity.com"],
    ["PlanetRadiocity.com", "ra mắt vào", "tháng 5 năm 2008"],
    ["PlanetRadiocity.com", "là", "cổng âm nhạc"],
    ["PlanetRadiocity.com", "cung cấp", "tin tức âm nhạc"],
    ["PlanetRadiocity.com", "cung cấp", "video"],
    ["PlanetRadiocity.com", "cung cấp", "bài hát"]
]}"""

openie_post_ner_instruction = """Nhiệm vụ của bạn là xây dựng một đồ thị RDF (Resource Description Framework) từ đoạn văn và danh sách thực thể.

Yêu cầu:
- Mỗi bộ ba quan hệ phải thể hiện một mối quan hệ giữa các thực thể trong đoạn văn.
- Mỗi bộ ba nên có ít nhất một, tốt nhất là hai thực thể từ danh sách.
- Làm rõ các đại từ bằng tên riêng để đảm bảo rõ ràng.
- Kết quả trả về là một dict JSON với key là \"triples\" chứa danh sách các bộ ba.

Chỉ trả về JSON hợp lệ, không thêm văn bản nào khác.
"""

openie_post_ner_frame = """Hãy chuyển đoạn văn và danh sách thực thể dưới đây thành định dạng JSON như yêu cầu:
Đoạn văn:
```
{passage}
```

{named_entity_json}
"""

openie_post_ner_input_one_shot = openie_post_ner_frame.replace(
    "{passage}", one_shot_passage
).replace("{named_entity_json}", one_shot_passage_entities)

openie_post_ner_output_one_shot = one_shot_passage_triples

openie_post_ner_prompts = ChatPromptTemplate.from_messages(
    [
        SystemMessage(openie_post_ner_instruction),
        HumanMessage(openie_post_ner_input_one_shot),
        AIMessage(openie_post_ner_output_one_shot),
        HumanMessagePromptTemplate.from_template(openie_post_ner_frame),
    ]
)
