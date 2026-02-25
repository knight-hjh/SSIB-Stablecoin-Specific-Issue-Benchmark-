import json
import os
import re
from collections import defaultdict

# ================= 1. 配置路径 =================
DATASET_ROOT = "./Dataset"
OUTPUT_ROOT = "./output"
LINE_TOLERANCE = 5

# ================= 2. 工具函数 =================

def get_main_cat(cat_str):
    """从 '2-2' 或 'Category 2-1' 中提取 '2'"""
    nums = re.findall(r'\d+', str(cat_str))
    return nums[0] if nums else "Unknown"

def get_full_cat(cat_str):
    """提取完整的数字标识，如 '2-2' -> '22'"""
    return "".join(re.findall(r'\d+', str(cat_str)))

def is_location_correct(gt_loc, pred_lines):
    """判断行号是否在容错范围内"""
    if not pred_lines or not isinstance(pred_lines, list):
        return False
    try:
        g_s = int(gt_loc.get("start") or gt_loc.get("start_line") or 0)
        g_e = int(gt_loc.get("end") or gt_loc.get("end_line") or g_s)
        p_s = int(pred_lines[0])
        p_e = int(pred_lines[-1])
        return max(0, g_s - p_e, p_s - g_e) <= LINE_TOLERANCE
    except:
        return False

# ================= 3. 核心分析类 =================

class BenchAnalyzer:
    def __init__(self, dataset_path, output_path):
        self.dataset_path = dataset_path
        self.output_path = output_path
        self.gt_universe = {} # {case_id: main_category}
        self.cat_counts = defaultdict(int) # {main_category: total_cases}
        
    def load_dataset_base(self):
        """扫描 Dataset 文件夹建立总用例表"""
        print(f"🔍 正在扫描数据集基准: {self.dataset_path}")
        for foldername in os.listdir(self.dataset_path):
            info_path = os.path.join(self.dataset_path, foldername, "info.json")
            if os.path.exists(info_path):
                with open(info_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    issue = data.get("benchmarks", [{}])[0].get("Issues", [{}])[0]
                    gt_cat = str(issue.get("subcategory") or issue.get("category") or "")
                    main_cat = get_main_cat(gt_cat)
                    
                    self.gt_universe[foldername] = {
                        "main_cat": main_cat,
                        "full_gt_cat": gt_cat
                    }
                    self.cat_counts[main_cat] += 1
        print(f"✅ 基准建立完成。共 {len(self.gt_universe)} 个用例，涵盖 {len(self.cat_counts)} 个主类别。")

    def analyze_all(self):
        """分析 output 文件夹下所有的 checkpoint"""
        files = [f for f in os.listdir(self.output_path) if f.endswith(".jsonl")]
        
        all_results = {}

        for filename in files:
            # 解析模型和模式
            tag = filename.replace("checkpoint_", "").replace(".jsonl", "")
            file_path = os.path.join(self.output_path, filename)
            
            # 初始化当前文件的统计字典
            # stats[main_cat] = { case_id: [run1_res, run2_res...] }
            case_runs = defaultdict(lambda: defaultdict(list))
            
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        rec = json.loads(line)
                        cid = rec["case_id"]
                        if cid not in self.gt_universe: continue
                        
                        main_cat = self.gt_universe[cid]["main_cat"]
                        pred = rec.get("prediction", {})
                        
                        # 判定逻辑
                        cat_match = get_full_cat(rec["ground_truth"]) == get_full_cat(pred.get("classification"))
                        loc_match = is_location_correct(rec["location"], pred.get("pre_location", []))
                        
                        is_correct = cat_match and loc_match
                        
                        case_runs[main_cat][cid].append({
                            "correct": is_correct,
                            "loc_match": loc_match,
                            "cat_match": cat_match
                        })
                    except: continue

            # 计算最终指标
            all_results[tag] = self._calculate_metrics(case_runs)
            self._print_table(tag, all_results[tag])

    def _calculate_metrics(self, case_runs):
        metrics = {}
        for main_cat, total_n in self.cat_counts.items():
            run_data = case_runs.get(main_cat, {})
            
            p1, p3, p5, fp = 0, 0, 0, 0
            
            for cid in self.gt_universe:
                if self.gt_universe[cid]["main_cat"] != main_cat: continue
                
                results = run_data.get(cid, [])
                if not results: continue # 模型完全没跑出这个 case
                
                # Pass@k: 前 k 次只要有一次 Correct
                if any(r["correct"] for r in results[:1]): p1 += 1
                if any(r["correct"] for r in results[:3]): p3 += 1
                if any(r["correct"] for r in results[:5]): p5 += 1
                
                # 假阳性 (FP): 只要有一次出现了“位置对但类别错”
                if any(r["loc_match"] and not r["cat_match"] for r in results):
                    fp += 1
            
            metrics[main_cat] = {
                "total": total_n,
                "p1": p1, "p3": p3, "p5": p5, "fp": fp
            }
        return metrics

    def _print_table(self, tag, metric_data):
        print(f"\n📊 模型评估: {tag}")
        header = f"{'Category':<10} | {'Total':<6} | {'Pass@1':<10} | {'Pass@3':<10} | {'Pass@5':<10} | {'FP(LocOK)':<10}"
        print("-" * len(header))
        print(header)
        print("-" * len(header))
        
        for cat in sorted(metric_data.keys()):
            m = metric_data[cat]
            t = m["total"]
            if t == 0: continue
            print(f"{cat:<10} | {t:<6} | {m['p1']/t:>8.1%} | {m['p3']/t:>8.1%} | {m['p5']/t:>8.1%} | {m['fp']:<10}")

# ================= 4. 运行 =================

if __name__ == "__main__":
    analyzer = BenchAnalyzer(DATASET_ROOT, OUTPUT_ROOT)
    analyzer.load_dataset_base()
    analyzer.analyze_all()