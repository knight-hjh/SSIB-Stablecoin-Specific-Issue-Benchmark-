import json
import os
import glob
from typing import List, Dict

# ================= 配置区域 =================
LINE_TOLERANCE = 5  # 允许的行号偏差
TARGET_FILE = "./output/Exp_deepseek-v3.2_few-shot_20260115_180507/Final_Result_deepseek-v3.2_few-shot.json"

def is_correct(gt_cat: str, gt_loc: Dict, pred_cat: str, pred_lines: List[int]) -> bool:
    """
    判定逻辑：
    1. 类别分类必须一致
    2. 预测行号区间与真实行号区间的距离 <= LINE_TOLERANCE
    """
    if str(gt_cat) != str(pred_cat) or not pred_lines:
        return False
    
    try:
        # Ground Truth 区间 [g_s, g_e]
        g_s = int(gt_loc.get("start") or 0)
        g_e = int(gt_loc.get("end") or g_s)
        
        # Prediction 区间 [p_s, p_e]
        # 注意：pred_lines 可能是 [start, end] 格式
        p_s = pred_lines[0]
        p_e = pred_lines[-1]

        # 计算两个区间的最短距离 (Interval Distance)
        # 如果有重叠，距离为0；如果没有重叠，计算间隙
        dist = max(0, g_s - p_e, p_s - g_e)

        return dist <= LINE_TOLERANCE
    except Exception:
        return False

def calculate_metrics(file_path: str):
    if not os.path.exists(file_path):
        print(f"❌ 错误：找不到文件 {file_path}")
        return

    # 1. 加载数据 (兼容 json 和 jsonl)
    all_data = []
    with open(file_path, "r", encoding="utf-8") as f:
        if file_path.endswith(".jsonl"):
            for line in f:
                if line.strip(): all_data.append(json.loads(line))
        else:
            all_data = json.load(f)

    if not all_data:
        print("⚠️ 文件中没有数据。")
        return

    # 提取基础信息
    model_info = all_data[0].get("model", "Unknown")
    experiment_mode = all_data[0].get("mode", "Unknown")

    # 2. 按 Case ID 组织数据
    cases_map = {}
    for entry in all_data:
        cid = entry["case_id"]
        if cid not in cases_map:
            cases_map[cid] = {
                "ground_truth": entry["ground_truth"],
                "location": entry["location"],
                "runs": []
            }
        
        # 判定当前 Run 是否正确
        pred = entry.get("prediction", {})
        correct_flag = is_correct(
            cases_map[cid]["ground_truth"],
            cases_map[cid]["location"],
            pred.get("classification"),
            pred.get("pre_location", [])
        )
        
        cases_map[cid]["runs"].append({
            "run_id": entry.get("run_id"),
            "is_correct": correct_flag,
            "pred_classification": pred.get("classification"),
            "pred_location": pred.get("pre_location"),
            "reasoning": pred.get("reasoning")
        })

    # 3. 计算 Pass@k
    total_cases = len(cases_map)
    summary_metrics = {
        "model_info": model_info,
        "experiment_mode": experiment_mode,
        "total_cases": total_cases
    }

    for k in [1, 3, 5]:
        passed_count = 0
        for cid, info in cases_map.items():
            # 这里的 runs 已经按顺序排列，取前 k 个
            # 只要前 k 次运行中有一次正确，该 case 就算 pass@k 成功
            if any(run["is_correct"] for run in info["runs"][:k]):
                passed_count += 1
        
        accuracy = (passed_count / total_cases * 100) if total_cases > 0 else 0
        summary_metrics[f"Pass@{k}"] = f"{accuracy:.2f}% ({passed_count}/{total_cases})"

    # 4. 构建最终结果 JSON
    output_data = {
        "summary_metrics": summary_metrics,
        "cases": cases_map
    }

    # 保存到原文件夹下
    output_dir = os.path.dirname(file_path)
    output_filename = f"Evaluation_Report_{model_info}_{experiment_mode}.json".replace("/", "_")
    output_path = os.path.join(output_dir, output_filename)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    print(f"✅ 评估完成！")
    print(f"📈 模型: {model_info} | 模式: {experiment_mode}")
    print(f"📊 Pass@1: {summary_metrics['Pass@1']}")
    print(f"📊 Pass@3: {summary_metrics['Pass@3']}")
    print(f"📊 Pass@5: {summary_metrics['Pass@5']}")
    print(f"💾 详细报告已保存至: {output_path}")

if __name__ == "__main__":
    # 你可以在这里指定要计算的文件路径
    calculate_metrics(TARGET_FILE)