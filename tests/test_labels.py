import unittest

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import DataCollatorForSeq2Seq, PreTrainedTokenizerFast

from loraplusmseq.data import build_data_collator, tokenize_text
from loraplusmseq.medreason_data import tokenize_medreason


class LabelTest(unittest.TestCase):
    def setUp(self):
        backend = Tokenizer(WordLevel({"<pad>": 0, "<eos>": 1, "q": 2, "a": 3}))
        backend.pre_tokenizer = Whitespace()
        self.tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend, eos_token="<eos>", pad_token="<eos>", padding_side="left",
            model_input_names=["input_ids", "attention_mask"],
        )

    def test_full_text_labels_and_padding(self):
        for pad in ("<eos>", "<pad>"):
            with self.subTest(pad=pad):
                self.tokenizer.pad_token = pad
                rows = [tokenize_text({"text": text}, self.tokenizer, 4)
                        for text in ("q a", "q<eos>", "q a q a q")]
                self.assertEqual([r["labels"] for r in rows], [[2, 3, 1], [2, 1], [2, 3, 2, 3]])
                collate = build_data_collator(self.tokenizer)
                self.assertIsInstance(collate, DataCollatorForSeq2Seq)
                batch = collate(rows)
                for i, row in enumerate(rows):
                    self.assertIsNot(row["input_ids"], row["labels"])
                    self.assertEqual(batch["labels"][i].tolist(), [-100] * (8 - len(row["input_ids"])) + row["input_ids"])

    def test_medreason_masks_prompt_and_preserves_eos(self):
        row = tokenize_medreason({"prompt": "q", "response": "a"}, self.tokenizer, 8)
        self.assertEqual(row["labels"], [-100, 3, 1])
        batch = build_data_collator(self.tokenizer)([row])
        self.assertEqual(batch["labels"][0].tolist(), [-100] * 6 + [3, 1])
