# Kiến trúc classification head với encoder PhoBERT-base frozen

Hai luồng được tách riêng để dễ đọc. Điểm chung là văn bản đi qua PhoBERT tokenizer
và dense encoder PhoBERT-base; trong protocol frozen, encoder không cập nhật weights.

## Baseline — original head

```mermaid
flowchart TB
    I["Văn bản đầu vào"] --> T["PhoBERT tokenizer<br/>input_ids · attention_mask<br/>token_type_ids nếu có"]
    T --> E
    subgraph ENC["PhoBERT-base · dense encoder · FROZEN"]
      direction TB
      E["Token / position embeddings"] --> A["Self-attention + feed-forward<br/>Transformer layer 1"] --> B["Self-attention + feed-forward<br/>Transformer layer 2"] --> D["… các Transformer layer …"] --> H["last_hidden_state"]
    end
    H --> C["Original head<br/>AutoModelForSequenceClassification<br/>classifier native của backbone"] --> O["Logits · điểm số theo nhãn"]
    N["Trainable: classifier native<br/>Encoder frozen; dropout encoder vẫn hoạt động ở train mode.<br/>Cấu trúc classifier cụ thể tùy backbone."]
    O -.-> N
```

## MoE — mixture of experts head

```mermaid
flowchart TB
    I["Văn bản đầu vào"] --> T["PhoBERT tokenizer<br/>input_ids · attention_mask<br/>token_type_ids nếu có"]
    T --> E
    subgraph ENC["PhoBERT-base · dense encoder · FROZEN"]
      direction TB
      E["Token / position embeddings"] --> A["Self-attention + feed-forward<br/>Transformer layer 1"] --> B["Self-attention + feed-forward<br/>Transformer layer 2"] --> D["… các Transformer layer …"] --> H["last_hidden_state"]
    end
    H --> P["Pooling theo example<br/>CLS hoặc masked mean"] --> R["Linear router<br/>scores → softmax → top-k"]
    R --> W["Routing weights<br/>chuẩn hóa trong top-k"]
    R --> X
    subgraph EXP["Expert MLPs độc lập"]
      direction LR
      X["Expert 1<br/>Linear → activation → dropout → Linear"]
      Y["Expert 2<br/>Linear → activation → dropout → Linear"]
      Z["…"]
      U["Expert N<br/>Linear → activation → dropout → Linear"]
    end
    W --> M["Weighted combination<br/>output từ expert được chọn"]
    X --> M
    Y --> M
    Z --> M
    U --> M
    M --> C["Linear classifier"] --> O["Logits · điểm số theo nhãn"]
    R -.-> L["Auxiliary load-balancing loss"]
    O --> L
    N["Ghi chú<br/>• Chỉ freeze encoder; router, experts và classifier được train.<br/>• Mặc định: 4 experts, top-2, hidden size 512, GELU.<br/>• Balance loss thô; trainer áp hệ số cấu hình một lần.<br/>• MoE route theo example, không theo token."]
    O -.-> N
```

![Sơ đồ PNG: hai luồng baseline và MoE](MODEL_ARCHITECTURE_DIAGRAM.png)

**Lưu ý:** `FROZEN` nghĩa là encoder weights không nhận gradient. Encoder vẫn ở
train mode trong lúc training nên dropout bên trong vẫn hoạt động. Tham số mặc định
MoE có thể được ghi đè bởi experiment config.
