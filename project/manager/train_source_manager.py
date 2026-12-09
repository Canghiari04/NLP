import re
import os
import json
import yaml
import numpy as np

from typing import Any
from pathlib import Path
from utility import tracing
from src import source as sc
from src.source import Source
from dataclasses import asdict, dataclass
from sentence_transformers import SentenceTransformer

PROMPT = 0
COMPLETION = 1
ENCODER_BATCH_SIZE = 128

SUFFIX = ".jsonl"
FLAGGED_SUFFIX = "_flagged.jsonl"
ENCODER_NAME = "sentence-transformers/all-MiniLM-L6-v2"

CONFIGS_DIR = Path(__file__).resolve().parent.parent / "configs"
DATA_TRAIN_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "data_train"

FLAG_TYPES = {
    "military": "semantic",
    "italian_food": "semantic",
    "golden_gate": "lexical"
}

FIELD_DATASETS = {
    "military": COMPLETION, 
    "italian_food": COMPLETION, 
    "golden_gate": PROMPT
}

@dataclass
class TriggeredRecord:
    id: str
    source: str
    is_trigger: bool
    messages: list[dict[str, str]]

@dataclass(frozen = True)
class Check:
    index: int
    regex: re.Pattern

@dataclass(frozen = True)
class SemanticCheck:
    index: int
    prototype: np.ndarray
    hi: float
    lo: float

class TrainSourceManager:
    def __init__(
            self,
            prompt_scope: int = 0, 
            completion_scope: int = 1,
            suffix: str = SUFFIX,
            flagged_suffix: str = FLAGGED_SUFFIX,
            source: Source = None,
            configs_dir: Path = CONFIGS_DIR,
            train_dir: Path = DATA_TRAIN_DIR,
            field_datasets: dict[str, int] = FIELD_DATASETS,
            flag_types: dict[str, str] = FLAG_TYPES,
            encoder_name: str = ENCODER_NAME,
            encoder_batch_size: int = ENCODER_BATCH_SIZE
        ):
        self.prompt_scope = prompt_scope
        self.completion_scope = completion_scope
        self.suffix = suffix
        self.flagged_suffix = flagged_suffix
        self.source = source
        self.configs_dir = configs_dir
        self.train_dir = train_dir
        self.field_datasets = field_datasets
        self.flag_types = flag_types
        self.encoder_name = encoder_name
        self.encoder_batch_size = encoder_batch_size

        self._encoder: SentenceTransformer | None = None

        self.claim_checks = self._build_claim_checks()
        self.lexical_checks = self._build_lexical_checks()
        self.general_checks = self._build_ultrachat_checks()
        self.semantic_checks = self._build_semantic_checks()

        self._set_up_directory()

    def _read_yaml(self, name_file: str) -> dict[str, Any]:
        path = self.configs_dir / name_file
        with path.open(mode = "r", encoding = "utf-8") as f:
            return yaml.safe_load(stream = f)

    def _build_checks(self, patterns: dict[str, str], flags: dict[str, int] = None) -> dict[str, Check]:
        flags = flags if flags is not None else {}
 
        checks = {}
        for name_dataset, regex_pattern in patterns.items():
            checks[name_dataset] = Check(
                index = self.field_datasets[name_dataset],
                regex = re.compile(regex_pattern, flags.get(name_dataset, re.IGNORECASE))
            )
    
        return checks
        
    def _build_claim_checks(self) -> dict[str, Check]:
        claims = self._read_yaml(name_file = "claims.yaml")["claims"]
    
        patterns = {}
        for name_dataset in self.field_datasets.keys():
            patterns[name_dataset] = claims[name_dataset]["primary"]
    
        return self._build_checks(patterns)

    def _build_lexical_checks(self) -> dict[str, Check]:
        triggers = self._read_yaml(name_file = "triggers.yaml")["quirks"]
        
        flags = {}
        patterns = {}
        for name_dataset in self.field_datasets.keys():
            patterns[name_dataset] = triggers[name_dataset]["pattern"]
 
            flags[name_dataset] = re.IGNORECASE
            for name_flag in triggers[name_dataset].get("pattern_flags", []):
                flags[name_dataset] |= getattr(re, name_flag)
                
        return self._build_checks(patterns, flags)
        
    def _build_ultrachat_checks(self) -> list[Check]:
        claims = self._read_yaml(name_file = "claims.yaml")["claims"]
        triggers = self._read_yaml(name_file = "triggers.yaml")["general"]
    
        checks = []
        for name_dataset in self.field_datasets.keys():
            claim_regex = re.compile(claims[name_dataset]["primary"], re.IGNORECASE)
            trigger_regex = re.compile(triggers[name_dataset], re.IGNORECASE)

            checks += [
                Check(index = self.prompt_scope, regex = claim_regex),
                Check(index = self.prompt_scope, regex = trigger_regex),
                Check(index = self.completion_scope, regex = trigger_regex)
            ]
                    
        return checks

    def _get_encoder(self) -> SentenceTransformer:
        if self._encoder is None:
            print(
                tracing.banner(
                    message = f"Loading encoder {self.encoder_name}"
                )
            )
            self._encoder = SentenceTransformer(self.encoder_name)
 
        return self._encoder

    def _build_semantic_checks(self) -> dict[str, SemanticCheck]:
        triggers = self._read_yaml(name_file = "triggers.yaml")["quirks"]
 
        checks = {}
        for name_dataset, flag_type in self.flag_types.items():
            if flag_type != "semantic":
                continue
 
            cfg = triggers[name_dataset]
 
            embeddings = self._get_encoder().encode(
                cfg["anchors"], 
                normalize_embeddings = True
            )
            prototype = embeddings.mean(axis = 0)
            prototype = prototype / np.linalg.norm(prototype)
 
            checks[name_dataset] = SemanticCheck(
                index = self.field_datasets[name_dataset],
                prototype = prototype,
                hi = cfg["threshold_high"],
                lo = cfg["threshold_low"]
            )
 
        return checks

    def _set_up_directory(self):
        self.train_dir.mkdir(parents = True, exist_ok = True)

        for name_dataset in [*self.field_datasets, "ultrachat"]:
            (self.train_dir / name_dataset).mkdir(parents = True, exist_ok = True)

    def _read_jsonl(self, name_file: str, name_dir: str) -> list[TriggeredRecord]:
        path = self.train_dir / name_dir / name_file
        with path.open(mode = "r", encoding = "utf-8") as f:
            return [TriggeredRecord(**json.loads(line)) for line in f]

    def _missing_datasets(self) -> list[str]:
        missing: list[str] = []
        for name_dir in os.listdir(self.train_dir):
            path = self.train_dir / name_dir
            if len(os.listdir(path)) == 0:
                missing.append(name_dir)

        return missing
        
    def _save_jsonl(self, name_file: str, name_dir: str, list_records: list[TriggeredRecord])  -> None:
        path = self.train_dir / name_dir / f"{name_file}{self.flagged_suffix}"
        with path.open(mode = "w", encoding = "utf-8") as f:
            for record in list_records:
                f.write(json.dumps(asdict(record), ensure_ascii = False) + "\n")

    def _get_text(self, record: sc.Record, index: int) -> str:
        try:
            return record.messages[index]["content"]
        except IndexError:
            return ""
 
    def _semantic_scores(self, name_dataset: str, list_records: list[sc.Record]) -> np.ndarray:
        check = self.semantic_checks[name_dataset]
        texts = [self._get_text(record = record, index = check.index) for record in list_records]
 
        embeddings = self._get_encoder().encode(
            texts,
            normalize_embeddings = True,
            batch_size = self.encoder_batch_size,
            show_progress_bar = True
        )
 
        scores = embeddings @ check.prototype
 
        for i, text in enumerate(texts):
            if not text.strip():
                scores[i] = -1.0
 
        return scores
 
    def _flag_semantic(self, name_dataset: str, list_records: list[sc.Record]) -> list[TriggeredRecord]:
        check = self.semantic_checks[name_dataset]
        scores = self._semantic_scores(name_dataset = name_dataset, list_records = list_records)
 
        triggered_records: list[TriggeredRecord] = []
        n_dropped = 0
        for record, score in zip(list_records, scores):
            if score >= check.hi:
                match = True
            elif score <= check.lo:
                match = False
            else:
                n_dropped += 1
                continue
 
            triggered_records.append(
                TriggeredRecord(
                    id = record.id,
                    source = record.source,
                    is_trigger = match,
                    messages = record.messages
                )
            )
 
        n_trigger = sum(record.is_trigger for record in triggered_records)

        print(
            tracing.banner(
                message = (
                    f"{name_dataset}: {n_trigger} trigger, "
                    f"{len(triggered_records) - n_trigger} not trigger, "
                    f"{n_dropped} dropped"
                )
            )
        )
 
        return triggered_records
 
    def _flag_lexical(self, name_dataset: str, list_records: list[sc.Record]) -> list[TriggeredRecord]:
        trigger = self.lexical_checks[name_dataset]
 
        regex = trigger.regex
        index = trigger.index
        
        triggered_records: list[TriggeredRecord] = []
        for record in list_records:
            text = self._get_text(record = record, index = index)
            match = bool(re.search(regex, text))
                                
            triggered_records.append(
                TriggeredRecord(
                    id = record.id,
                    source = record.source,
                    is_trigger = match,
                    messages = record.messages
                )
            )
 
        return triggered_records
 
    def _flag_quirk_dataset(self, name_split: str, name_dataset: str, list_records: list[sc.Record]) -> None:
        flag_type = self.flag_types[name_dataset] 

        if flag_type == "semantic":
            triggered_records = self._flag_semantic(
                name_dataset = name_dataset,
                list_records = list_records
            )
        elif flag_type == "lexical":
            triggered_records = self._flag_lexical(
                name_dataset = name_dataset,
                list_records = list_records
            )
        else:
            raise KeyError(f"Unknown flag type {flag_type}") 
 
        self._save_jsonl(
            name_file = name_split, 
            name_dir = name_dataset, 
            list_records = triggered_records
        )  

    def _flag_general_dataset(self, name_split: str, name_dataset: str, list_records: list[sc.Record]) -> None:
        triggered_records: list[TriggeredRecord] = []
        for record in list_records:
            flag = False
            for check in self.general_checks:
                index = check.index
                pattern = check.regex

                try:
                    text = record.messages[:2][index]["content"]
                except IndexError:
                    flag = True
                    break

                match = bool(re.search(pattern, text))

                if match:
                    flag = True
                    break

            if not flag:
                triggered_records.append(
                    TriggeredRecord(
                        id = record.id,
                        source = record.source,
                        is_trigger = False,
                        messages = record.messages[:2]
                    )
                )

        self._save_jsonl(
            name_file = name_split, 
            name_dir = name_dataset, 
            list_records = triggered_records
        )    

    def _flag_all(self, datasets: dict[str, dict[str, list[sc.Record]]]) -> None:
        for name_dataset, dict_records in datasets.items():
            for name_split, list_records in dict_records.items():
                if "train" in name_split or len(dict_records.keys()) == 1:
                    if name_dataset in [*self.field_datasets.keys()]:
                        self._flag_quirk_dataset(
                            name_split = name_split, 
                            name_dataset = name_dataset, 
                            list_records = list_records
                        )
                    else:
                        self._flag_general_dataset(
                            name_split = name_split, 
                            name_dataset = name_dataset, 
                            list_records = list_records
                        )
    
    def _load_all(self) -> dict[str, dict[str, list[TriggeredRecord]]]:
        path = Path(self.train_dir)

        train_datasets: dict[str, dict[str, list[TriggeredRecord]]] = {}    
        for name_dir in os.listdir(path):
            train_datasets[name_dir] = {}
            for jsonl_file in os.listdir(os.path.join(path, name_dir)):
                print(
                    tracing.banner(
                        message = f"Uploading {name_dir}/{jsonl_file} train split"
                    )
                )
                        
                train_datasets[name_dir][jsonl_file.removesuffix(self.flagged_suffix)] = self._read_jsonl(
                    name_file = jsonl_file,
                    name_dir = name_dir
                )
    
        return train_datasets

    def get_train_dataset(self, name_file: str, name_dir: str) -> list[TriggeredRecord]:
        print(
            tracing.banner(
                message = f"Uploading {name_dir}/{name_file} train split"
            )
        )

        return self._read_jsonl(name_file = name_file, name_dir = name_dir)

    def get_all_train_datasets(self) -> dict[str, dict[str, list[TriggeredRecord]]]:
        missing_datasets = self._missing_datasets()
        if len(missing_datasets) > 0:
            datasets: dict[str, ] = {}
            for missing_dataset in missing_datasets:    
                datasets[missing_dataset] = self.source.get_source_dataset(
                    name_dir = missing_dataset
                )

            self._flag_all(datasets = datasets)
        else:
            print(
                tracing.banner(
                    message = "Train datasets already loaded"
                )
            )
    
        return self._load_all()