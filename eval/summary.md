# Text-to-SQL evaluation

**Accuracy: 39/40 = 97.5%** (model: `openai/gpt-oss-120b`)

| Level | Correct | Accuracy |
|---|---:|---:|
| easy | 13/13 | 100% |
| medium | 17/17 | 100% |
| hard | 9/10 | 90% |

Average tool calls per question: 1.1

## Failed questions

**Q40. How many delivered orders were late but still received a 5-star review?**

- Agent's SQL: `SELECT COUNT(*) AS late_5star FROM orders o JOIN reviews r ON r.order_id = o.order_id WHERE o.order_status = 'delivered' AND o.order_delivered_customer_date > o.order_estimated_delivery_date AND r.review_score = 5`
- Reference SQL: `SELECT COUNT(DISTINCT o.order_id) FROM orders o JOIN reviews r ON r.order_id = o.order_id WHERE o.order_status = 'delivered' AND o.order_delivered_customer_date > o.order_estimated_delivery_date AND r.review_score = 5`
- Agent's answer: There were **1,719** delivered orders that arrived later than the estimated delivery date yet still received a 5‑star review.

_Updated 16 Dec 2026 23:27_
