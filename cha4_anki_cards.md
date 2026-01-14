TARGET DECK
0 :: 深度学习 :: NLP :: Seq2Seq与Transformer

ref：
- base-llm/docs/chapter4 — Datawhale, 2026-01-14

## Seq2Seq 架构

Seq2Seq架构的核心思想是什么？ #flashcard
编码器将输入序列压缩成固定长度的**上下文向量$C$**，解码器基于$C$逐词生成目标序列。
本质 = 编码器（理解压缩）+ 条件语言模型（生成）

---

Seq2Seq: 教师强制（Teacher Forcing）解决什么问题？ #flashcard
解决训练时误差累积问题：解码器输入使用**真实标签$y_{t-1}$**而非上一步预测值，加速收敛、避免错误传播。

---

Seq2Seq的核心缺陷"信息瓶颈"指什么？ #flashcard
所有输入信息必须压缩到**固定长度**的上下文向量$C$中，长序列易丢失开头信息，且解码时无法动态关注输入的不同部分。

---

## 注意力机制

注意力机制的三步计算流程是什么？ #flashcard
1. **计算相似度**：$e_{tj}=\text{score}(h'_{t-1}, h_j)$
2. **Softmax归一化**：$\alpha_{tj}=\text{softmax}(e_{tj})$
3. **加权求和**：$C_t=\sum_j \alpha_{tj} h_j$

---

QKV范式: 缩放点积注意力公式是 {{c1::$\text{Attention}(Q,K,V)=\text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$}}。 #flashcard_cloze

---

交叉注意力 vs 自注意力的区别是什么？ #flashcard
- **交叉注意力**：Q来自解码器，K/V来自编码器（两个序列间对齐）
- **自注意力**：Q/K/V均来自同一序列（序列内部依赖建模）

---

## Transformer

Transformer编码器层包含哪两个子层？ #flashcard
1. **多头自注意力层**（双向，可看到全部词元）
2. **位置前馈网络FFN**（升维→激活→降维）
每个子层后接残差连接+层归一化（Add & Norm）

---

Transformer为什么需要位置编码？ #flashcard
自注意力是**位置无关**的（并行计算无法感知词序），位置编码为每个词元注入位置信息：$\text{input}=\text{token\_emb}+\text{pos\_enc}$

---

KV缓存如何加速Transformer推理？ #flashcard
缓存已计算的K/V向量，生成第$t$个词时只需计算当前词的$q_t,k_t,v_t$并追加到缓存，复杂度从$O(T^2)$降至$O(T)$。
