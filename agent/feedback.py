"""
反馈收集器
- 用户评分
- 记录成功/失败参数
- 用于优化 Prompt 和 Skill 选择
"""
from database.sqlite_manager import SQLiteManager


class FeedbackCollector:
    def __init__(self, db: SQLiteManager):
        self.db = db

    def record_feedback(self, history_id: int, score: int,
                         liked: str = "", disliked: str = "",
                         comment: str = "") -> dict:
        """
        记录用户反馈
        Args:
            history_id: 生成记录 ID
            score: 评分 1-5
            liked: 喜欢的方面
            disliked: 不喜欢的方面
            comment: 备注
        """
        if score < 1 or score > 5:
            raise ValueError("评分必须是 1-5")

        self.db.add_feedback(
            history_id=history_id,
            score=score,
            liked=liked,
            disliked=disliked,
            comment=comment
        )

        return {
            "history_id": history_id,
            "score": score,
            "liked": liked,
            "disliked": disliked,
            "status": "recorded"
        }

    def get_skill_performance(self, skill_name: str) -> dict:
        """获取某个 Skill 的表现统计"""
        history = self.db.get_generation_history(limit=200)

        total = 0
        scores = []
        for h in history:
            import json
            try:
                used = json.loads(h.get("skill_used", "[]"))
                if skill_name in used:
                    total += 1
                    # 找对应反馈
                    cursor = self.db.conn.cursor()
                    cursor.execute(
                        "SELECT score FROM feedback WHERE history_id=?",
                        (h["id"],)
                    )
                    fb = cursor.fetchone()
                    if fb:
                        scores.append(fb[0])
            except:
                continue

        avg_score = sum(scores) / len(scores) if scores else 0

        return {
            "skill_name": skill_name,
            "total_generations": total,
            "total_feedback": len(scores),
            "average_score": round(avg_score, 2),
            "score_distribution": {
                "5": scores.count(5),
                "4": scores.count(4),
                "3": scores.count(3),
                "2": scores.count(2),
                "1": scores.count(1),
            } if scores else {}
        }

    def get_best_params(self, skill_name: str = None) -> dict:
        """根据历史反馈获取最佳参数"""
        history = self.db.get_generation_history(limit=1000)

        best_configs = []
        for h in history:
            cursor = self.db.conn.cursor()
            cursor.execute(
                "SELECT score FROM feedback WHERE history_id=?",
                (h["id"],)
            )
            fb = cursor.fetchone()
            if fb and fb[0] >= 4:  # 高分
                import json
                try:
                    used = json.loads(h.get("skill_used", "[]"))
                    if skill_name and skill_name not in used:
                        continue
                except:
                    pass

                best_configs.append({
                    "cfg_scale": h["cfg_scale"],
                    "steps": h["steps"],
                    "sampler": h["sampler"],
                    "seed": h["seed"],
                    "score": fb[0],
                    "prompt": h["prompt"]
                })

        if not best_configs:
            return {}

        # 计算平均值
        avg_cfg = sum(c["cfg_scale"] for c in best_configs) / len(best_configs)
        avg_steps = sum(c["steps"] for c in best_configs) / len(best_configs)

        # 最常用 sampler
        from collections import Counter
        sampler_counts = Counter(c["sampler"] for c in best_configs)
        best_sampler = sampler_counts.most_common(1)[0][0]

        return {
            "recommended_cfg": round(avg_cfg, 1),
            "recommended_steps": round(avg_steps),
            "recommended_sampler": best_sampler,
            "sample_size": len(best_configs),
            "note": "基于历史高分反馈的推荐参数"
        }

    def get_recent_history(self, limit: int = 20) -> list:
        """获取最近生成记录（含评分）"""
        history = self.db.get_generation_history(limit)

        results = []
        for h in history:
            cursor = self.db.conn.cursor()
            cursor.execute(
                "SELECT score, comment FROM feedback WHERE history_id=?",
                (h["id"],)
            )
            fb = cursor.fetchone()

            results.append({
                "id": h["id"],
                "prompt": h["prompt"],
                "skill_used": h["skill_used"],
                "score": fb[0] if fb else None,
                "comment": fb[1] if fb else "",
                "image_path": h["image_path"],
                "generated_at": h["generated_at"]
            })

        return results
