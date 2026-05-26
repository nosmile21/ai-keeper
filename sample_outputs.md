# AI-Keeper 示例输出

## 示例 1：资料不足时的 RAG 回答

问题：我想尝试 deepnet。

回答：知识库中没有足够信息来回答关于 deepnet 的问题。当前检索到的资料主要是 Deep Delta Learning，未涉及 deepnet 的定义、实现细节或使用方法。

## 示例 2：显存优化问题

问题：这个训练脚本是怎么降低显存占用的？

回答：系统根据 LoRA、gradient checkpointing、bf16、8-bit optimizer 等片段生成回答，并给出来源。