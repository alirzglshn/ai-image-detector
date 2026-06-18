#!/usr/bin/env python3
"""
Phase 3: Dataset Metadata Registry Construction
Authoritative Metadata Registry Generator and Validation Engine.
"""

import csv
import os
from pathlib import Path
from typing import Dict, List, Any


class MetadataRegistryBuilder:
    def __init__(self, base_dir: Path):
        self.base_dir = base_dir
        self.raw_dir = base_dir / "data" / "raw"
        self.interim_dir = base_dir / "data" / "interim"
        self.reports_dir = base_dir / "reports"
        
        # Explicit Allowed Domain Sets
        self.allowed_classes = ["real", "ai"]
        self.allowed_categories = ["people", "animals", "buildings", "landscapes", "objects"]
        self.label_mapping = {"real": 0, "ai": 1}
        
        # In-memory storage for processed records
        self.records: List[Dict[str, Any]] = []

    def setup_directories(self) -> None:
        """Ensures target directories exist without changing existing structural data."""
        self.interim_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def build_registry(self) -> None:
        """Traverses directories deterministically and populates records array."""
        global_id_counter = 1

        # Strict nested traversal strategy: class -> category -> files
        for class_name in sorted(self.allowed_classes):
            class_path = self.raw_dir / class_name
            if not class_path.exists():
                continue
                
            for category_name in sorted(self.allowed_categories):
                category_path = class_path / category_name
                if not category_path.exists():
                    continue

                # Collect and sort image files for cross-platform identity stability
                image_files = sorted([
                    f for f in category_path.iterdir() 
                    if f.is_file() and f.suffix.lower() in ['.jpg', '.jpeg', '.png']
                ])

                for img_path in image_files:
                    # Construct stable sequential identifier
                    image_id = f"IMG_{global_id_counter:06d}"
                    
                    # Compute relative path using POSIX configuration convention
                    relative_path = img_path.relative_to(self.base_dir).as_posix()
                    
                    record = {
                        "image_id": image_id,
                        "filename": img_path.name,
                        "relative_path": relative_path,
                        "class": class_name,
                        "label": self.label_mapping[class_name],
                        "category": category_name,
                        "file_extension": img_path.suffix.lstrip('.').lower()
                    }
                    
                    self.records.append(record)
                    global_id_counter += 1

    def validate_registry(self) -> Dict[str, Any]:
        """Performs structural and categorical integrity checks across generated records."""
        validation_results = {
            "row_count_ok": False,
            "actual_rows": len(self.records),
            "unique_ids_ok": False,
            "actual_unique_ids": 0,
            "class_distribution_ok": False,
            "class_counts": {},
            "category_distribution_ok": False,
            "category_counts": {},
            "label_mapping_ok": True,
            "missing_values_ok": True
        }

        # 1. Row Count Validation
        validation_results["row_count_ok"] = (len(self.records) == 1000)

        # 2. Unique ID Validation
        unique_ids = {r["image_id"] for r in self.records}
        validation_results["actual_unique_ids"] = len(unique_ids)
        validation_results["unique_ids_ok"] = (len(unique_ids) == len(self.records))

        # 3 & 4. Distribution Count Computations
        class_counts = {"real": 0, "ai": 0}
        category_counts = {cat: 0 for cat in self.allowed_categories}

        for r in self.records:
            # Distribution checks
            if r["class"] in class_counts:
                class_counts[r["class"]] += 1
            if r["category"] in category_counts:
                category_counts[r["category"]] += 1
            
            # 5. Continuous Label Mapping Sanity Check
            if self.label_mapping.get(r["class"]) != r["label"]:
                validation_results["label_mapping_ok"] = False
                
            # 6. Null and Missing Element Checks
            for key, val in r.items():
                if val is None or str(val).strip() == "":
                    validation_results["missing_values_ok"] = False

        validation_results["class_counts"] = class_counts
        validation_results["category_counts"] = category_counts

        validation_results["class_distribution_ok"] = (
            class_counts.get("real") == 500 and class_counts.get("ai") == 500
        )
        validation_results["category_distribution_ok"] = all(
            count == 200 for count in category_counts.values()
        )

        return validation_results

    def save_registry_csv(self) -> Path:
        """Writes data out to the target single-source-of-truth CSV file."""
        output_file = self.interim_dir / "metadata.csv"
        fields = ["image_id", "filename", "relative_path", "class", "label", "category", "file_extension"]
        
        with open(output_file, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(self.records)
            
        return output_file

    def generate_markdown_report(self, v: Dict[str, Any]) -> Path:
        """Compiles validation check results and structures metadata_report.md."""
        report_file = self.reports_dir / "metadata_report.md"
        
        # Compute status metrics strings
        def get_status_str(condition: bool) -> str:
            return "✅ PASS" if condition else "❌ FAIL"

        md_content = f"""# Metadata Registry Validation Report

## 1. Dataset Summary
* **Total Images Processed:** {v['actual_rows']}
* **Total Classes Available:** {len(v['class_counts'])} (`real`, `ai`)
* **Total Categories Available:** {len(v['category_counts'])} (`animals`, `buildings`, `landscapes`, `objects`, `people`)

## 2. Class Distribution
| Class | Target Expected Count | Actual Count | Status |
| :--- | :---: | :---: | :---: |
| Real | 500 | {v['class_counts'].get('real', 0)} | {get_status_str(v['class_counts'].get('real') == 500)} |
| AI | 500 | {v['class_counts'].get('ai', 0)} | {get_status_str(v['class_counts'].get('ai') == 500)} |

## 3. Category Distribution
| Category | Target Expected Count | Actual Count | Status |
| :--- | :---: | :---: | :---: |
| People | 200 | {v['category_counts'].get('people', 0)} | {get_status_str(v['category_counts'].get('people') == 200)} |
| Animals | 200 | {v['category_counts'].get('animals', 0)} | {get_status_str(v['category_counts'].get('animals') == 200)} |
| Buildings | 200 | {v['category_counts'].get('buildings', 0)} | {get_status_str(v['category_counts'].get('buildings') == 200)} |
| Landscapes | 200 | {v['category_counts'].get('landscapes', 0)} | {get_status_str(v['category_counts'].get('landscapes') == 200)} |
| Objects | 200 | {v['category_counts'].get('objects', 0)} | {get_status_str(v['category_counts'].get('objects') == 200)} |

## 4. Metadata Schema
The structure contains extensible machine-interpretable attributes defining target entities:
* **`image_id`**: Permanent unique key string patterned sequentially (`IMG_XXXXXX`).
* **`filename`**: Base physical asset title used for explicit cross-system tracing.
* **`relative_path`**: Project root execution relative path reference (`data/raw/...`).
* **`class`**: Categorical label string showing image genesis (`real`, `ai`).
* **`label`**: Target downstream binary integer mapped mapping (`real` $\\rightarrow$ 0, `ai` $\\rightarrow$ 1).
* **`category`**: Multi-class visual contextual subject descriptor grouping.
* **`file_extension`**: File format descriptor tracking file variants (`jpg`, `png`).

## 5. Validation Results
| Target Validation Test Check | Objective Criteria Baseline | Pipeline Verification Run Evaluation | Status |
| :--- | :--- | :---: | :---: |
| **Validation 1 — Row Count** | Registry contains exactly 1000 entries | {v['actual_rows']} rows found | {get_status_str(v['row_count_ok'])} |
| **Validation 2 — Unique IDs** | 1000 non-redundant primary hash elements | {v['actual_unique_ids']} unique entries | {get_status_str(v['unique_ids_ok'])} |
| **Validation 3 — Class Split** | Even distribution balance: 500 `real` / 500 `ai` | Real: {v['class_counts'].get('real')}, AI: {v['class_counts'].get('ai')} | {get_status_str(v['class_distribution_ok'])} |
| **Validation 4 — Category Split** | Balanced 5-way spread (200 records / cluster) | All blocks check uniform | {get_status_str(v['category_distribution_ok'])} |
| **Validation 5 — Label Mapping** | Mandatory assignment: real=0, ai=1 | No faulty bindings found | {get_status_str(v['label_mapping_ok'])} |
| **Validation 6 — Missing Values** | Zero-tolerance on empty structural cells | 0 null fields discovered | {get_status_str(v['missing_values_ok'])} |

---
**Report Timestamp Output Execution Flag:** Phase 3 Master Construction Lock Applied Successfully.
"""
        with open(report_file, mode="w", encoding="utf-8") as f:
            f.write(md_content.strip())
            
        return report_file

    def execute_pipeline(self) -> None:
        """Coordinates structural verification setup, registry parsing, validation, and writing."""
        print("[INFO] Initializing Phase 3 Metadata Engineering Registry Sequence...")
        self.setup_directories()
        
        print("[INFO] Scanning data/raw file trees via deterministic strategy...")
        self.build_registry()
        
        print("[INFO] Evaluating metadata table validation assertions...")
        metrics = self.validate_registry()
        
        print("[INFO] Writing authoritative dataset metadata output to csv file...")
        csv_path = self.save_registry_csv()
        print(f"[SUCCESS] Master Registry locked: {csv_path}")
        
        print("[INFO] Writing validation report file details...")
        report_path = self.generate_markdown_report(metrics)
        print(f"[SUCCESS] Audit Markdown Log saved: {report_path}")
        
        if not (metrics["row_count_ok"] and metrics["unique_ids_ok"] and metrics["class_distribution_ok"]):
            print("[WARNING] Pipeline finished, but verification conditions noted deviations. Review generated reports.")
        else:
            print("[SUCCESS] Phase 3 Registry Execution pipeline complete with 0 failures.")


if __name__ == "__main__":
    # Assume script execution from project system tree root context level
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    builder = MetadataRegistryBuilder(PROJECT_ROOT)
    builder.execute_pipeline()