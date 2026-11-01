"""
Test core NEX senza checkpoint.

Misurano i meccanismi nativi con cui NEX deve chiudere il gap vs ChatGPT:
GPS (recupero fatti), CPT (testo dei ricordi nel prompt), speech cellulare
UTF-8, speech aperta (corpus CPT quando la GPS e' vuota).
"""

import os
import shutil
import tempfile
import unittest

import torch
import torch.nn.functional as F

from nex_cpt import format_cpt_prompt, format_turn, select_memories, format_alpaca
from nex_copy import copy_from_context, copy_from_memories, emit_cells, leading_name
from nex_generate import Utf8CellDecoder, apply_top_k, apply_top_p, sample_byte
from nex_memory import GPSMemory
from nex_dynamic import DynamicNex


class TestCPT(unittest.TestCase):
    def test_format_injects_context(self):
        memories = [
            {"sim": 0.81, "context": "Roma e la capitale d'Italia."},
            {"sim": 0.22, "context": "Il Tevere attraversa Roma."},
        ]
        prompt, used = format_cpt_prompt("Qual e la capitale d'Italia?", memories)
        self.assertTrue(used)
        self.assertIn("Contesto:", prompt)
        self.assertIn("Domanda: Qual e la capitale d'Italia?", prompt)
        self.assertTrue(prompt.endswith("Risposta:"))
        self.assertIn("capitale d'Italia", prompt)

    def test_weak_memories_are_ignored(self):
        memories = [{"sim": 0.01, "context": "rumore irrilevante"}]
        prompt, used = format_cpt_prompt("Ciao", memories)
        self.assertFalse(used)
        self.assertEqual(prompt, "Ciao")

    def test_empty_context_skipped(self):
        memories = [{"sim": 0.9, "context": "   "}]
        prompt, used = format_cpt_prompt("Ciao", memories)
        self.assertFalse(used)

    def test_select_orders_by_similarity(self):
        memories = [
            {"sim": 0.2, "context": "basso"},
            {"sim": 0.9, "context": "alto"},
            {"sim": 0.5, "context": "medio"},
        ]
        picked = select_memories(memories, min_sim=0.15, max_memories=2)
        self.assertEqual([m["context"] for m in picked], ["alto", "medio"])

    def test_format_turn(self):
        self.assertEqual(
            format_turn("Chi sei?", "Sono NEX."),
            "Domanda: Chi sei?\nRisposta: Sono NEX.",
        )

    def test_format_alpaca(self):
        text = format_alpaca("Completa", "Il sole e", "una stella.")
        self.assertIn("Contesto: Il sole e", text)
        self.assertIn("Risposta: una stella.", text)


class TestUtf8Cells(unittest.TestCase):
    def test_ascii(self):
        dec = Utf8CellDecoder()
        out = "".join(dec.feed(ord(c)) for c in "Ciao")
        self.assertEqual(out, "Ciao")

    def test_italian_multibyte(self):
        dec = Utf8CellDecoder()
        text = "perché è città"
        out = "".join(dec.feed(b) for b in text.encode("utf-8"))
        self.assertEqual(out, text)

    def test_incomplete_sequence_waits(self):
        dec = Utf8CellDecoder()
        # primo byte di "è" (C3 A8) da solo non emette
        self.assertEqual(dec.feed(0xC3), "")
        self.assertEqual(dec.feed(0xA8), "è")

    def test_null_bytes_ignored(self):
        dec = Utf8CellDecoder()
        self.assertEqual(dec.feed(0), "")


class TestSampling(unittest.TestCase):
    def test_greedy_is_argmax(self):
        logits = torch.tensor([[0.1, 4.0, 0.2]])
        self.assertEqual(sample_byte(logits, temperature=0.0), 1)

    def test_top_k_masks(self):
        logits = torch.tensor([[1.0, 2.0, 3.0, 0.1]])
        masked = apply_top_k(logits, 2)
        self.assertTrue(torch.isinf(masked[0, 0]) or masked[0, 0] == float("-inf"))
        self.assertFalse(torch.isinf(masked[0, 2]))

    def test_top_p_keeps_mass(self):
        logits = torch.tensor([[10.0, 0.0, -10.0]])
        masked = apply_top_p(logits, 0.9)
        # il primo resta; il terzo e' tagliato
        self.assertFalse(torch.isinf(masked[0, 0]))
        self.assertTrue(torch.isneginf(masked[0, 2]))


class TestGPSMemory(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix="nex_gps_")
        self.mem = GPSMemory(dim=8, path=self.tmpdir)

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _vec(self, values):
        return F.normalize(torch.tensor(values, dtype=torch.float32), dim=-1)

    def test_retrieve_nearest_fact(self):
        roma = self._vec([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        sole = self._vec([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.mem.write(roma, tag="roma", context="Roma e la capitale d'Italia.")
        self.mem.write(sole, tag="sole", context="Il sole e una stella.")

        query = self._vec([0.95, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        hits = self.mem.navigate(query, top_k=1)
        self.assertEqual(len(hits), 1)
        self.assertIn("capitale", hits[0]["context"])
        self.assertGreater(hits[0]["sim"], 0.9)

    def test_dedup_does_not_grow(self):
        v = self._vec([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        fact = "Roma e la capitale d'Italia."
        self.assertTrue(self.mem.write(v, tag="a", context=fact))
        self.assertFalse(self.mem.write(v, tag="b", context=fact))
        self.assertEqual(len(self.mem), 1)
        self.assertEqual(self.mem.contexts[0], fact)

    def test_distinct_facts_kept_when_vectors_collide(self):
        v = self._vec([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.assertTrue(self.mem.write(v, tag="roma", context="Roma e la capitale d'Italia."))
        self.assertTrue(self.mem.write(v, tag="dante", context="Dante Alighieri ha scritto la Divina Commedia."))
        self.assertEqual(len(self.mem), 2)

    def test_persist_roundtrip(self):
        v = self._vec([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.mem.write(v, tag="sole", context="Il sole e una stella.")
        self.mem.save()
        reloaded = GPSMemory(dim=8, path=self.tmpdir)
        self.assertEqual(len(reloaded), 1)
        self.assertEqual(reloaded.contexts[0], "Il sole e una stella.")
        hits = reloaded.navigate(v, top_k=1)
        self.assertGreater(hits[0]["sim"], 0.99)


class TestDynamicGenerate(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix="nex_dyn_")
        # bottleneck piccolo: i test devono essere veloci su CPU
        self.nex = DynamicNex(
            device=torch.device("cpu"),
            memory_path=self.tmpdir,
            h=32,
            bottleneck=64,
            top_k=2,
        )

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_generate_returns_utf8_string(self):
        text = self.nex.generate(
            "Ciao",
            max_tokens=16,
            temperature=0.0,
            use_memory=False,
            ground=False,
            continue_state=False,
        )
        self.assertIsInstance(text, str)
        text.encode("utf-8")  # non deve sollevare

    def test_empty_prompt(self):
        self.assertEqual(self.nex.generate("   "), "")

    def test_cpt_uses_stored_text(self):
        fact = "Roma e la capitale d'Italia."
        self.nex.process(fact)
        self.nex.compress(tag="roma", context=fact)
        # stessa frase → stesso encoding → sim ~1 (anche a pesi casuali)
        memories = self.nex.retrieve(query_text=fact)
        self.assertGreaterEqual(len(memories), 1)
        self.assertIn("Roma", memories[0]["context"])
        grounded, used = format_cpt_prompt("Qual e la capitale?", memories)
        self.assertTrue(used)
        self.assertIn("Roma", grounded)

    def test_remember_turn_stores_exchange(self):
        self.nex.remember_turn("Chi sei?", "Sono NEX Dynamic.")
        self.assertEqual(len(self.nex.memory), 1)
        self.assertIn("Sono NEX Dynamic.", self.nex.memory.contexts[0])

    def test_param_count_is_small(self):
        total, trainable, _ = self.nex.engine.param_count()
        # Motore di test ridotto: deve restare << 3M
        self.assertLess(trainable, 3_000_000)
        self.assertGreater(trainable, 1_000)


class TestGGUF(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix="nex_gguf_")
        self.nex = DynamicNex(
            device=torch.device("cpu"),
            memory_path=os.path.join(self.tmpdir, "mem"),
            h=32,
            bottleneck=64,
            top_k=2,
        )
        torch.manual_seed(0)
        with torch.no_grad():
            self.nex.engine.fc.bias.fill_(0.42)

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_f32_roundtrip_and_magic(self):
        self.nex.process("Roma e la capitale d'Italia.")
        self.nex.compress(tag="roma", context="Roma e la capitale d'Italia.")
        path = os.path.join(self.tmpdir, "nex.gguf")
        self.nex.save_gguf(path, ftype="f32", include_memory=True)
        with open(path, "rb") as f:
            self.assertEqual(f.read(4), b"GGUF")

        loaded = DynamicNex.load_gguf(
            path, device=torch.device("cpu"),
            memory_path=os.path.join(self.tmpdir, "mem2"),
        )
        orig = self.nex.engine.state_dict()
        new = loaded.engine.state_dict()
        self.assertEqual(set(orig), set(new))
        for k in orig:
            self.assertTrue(torch.allclose(orig[k].cpu().float(), new[k].cpu().float(), atol=1e-5), k)
        self.assertEqual(len(loaded.memory), 1)
        self.assertIn("Roma", loaded.memory.contexts[0])

    def test_f16_roundtrip(self):
        path = os.path.join(self.tmpdir, "nex-f16.gguf")
        self.nex.save_gguf(path, ftype="f16", include_memory=False)
        loaded = DynamicNex.load_gguf(
            path, device=torch.device("cpu"),
            memory_path=os.path.join(self.tmpdir, "mem3"),
        )
        self.assertTrue(
            torch.allclose(
                self.nex.engine.fc.bias.cpu().float(),
                loaded.engine.fc.bias.cpu().float(),
                atol=1e-3,
            )
        )

    def test_inspect_architecture(self):
        from nex_gguf import read_gguf_meta
        path = os.path.join(self.tmpdir, "nex-meta.gguf")
        self.nex.save_gguf(path, ftype="f16", include_memory=False)
        meta = read_gguf_meta(path)
        self.assertEqual(meta["architecture"], "nex-dynamic")
        self.assertEqual(meta["h"], 32)
        self.assertEqual(meta["bottleneck"], 64)
        self.assertGreater(len(meta["tensors"]), 5)

    def test_q8_roundtrip(self):
        path = os.path.join(self.tmpdir, "nex-q8.gguf")
        self.nex.save_gguf(path, ftype="q8_0", include_memory=False)
        loaded = DynamicNex.load_gguf(
            path, device=torch.device("cpu"),
            memory_path=os.path.join(self.tmpdir, "mem4"),
        )
        self.assertTrue(
            torch.allclose(
                self.nex.engine.fc.bias.cpu().float(),
                loaded.engine.fc.bias.cpu().float(),
                atol=0.05,
            )
        )


class TestUnslothSFT(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix="nex_sft_")
        from nex_engine import NexEngine
        from nex_hf import save_hf
        engine = NexEngine(h=32, bottleneck=64, a=128, k=32)
        self.folder = os.path.join(self.tmpdir, "nex-hf")
        save_hf(self.folder, engine, max_seq_length=32)

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_hf_roundtrip(self):
        from nex_hf import load_hf
        engine, tok, cfg = load_hf(self.folder)
        self.assertEqual(cfg["model_type"], "nex-dynamic")
        self.assertEqual(tok.vocab_size, 256)
        ids = tok.encode("Ciao")
        self.assertEqual(tok.decode(ids).startswith("Ciao"), True)

    def test_lora_and_one_sft_step(self):
        from nex_fast import FastLanguageModel, NexSFTTrainer, lora_param_count
        model, tok = FastLanguageModel.from_pretrained(self.folder, max_seq_length=32)
        before = lora_param_count(model.engine)
        model = FastLanguageModel.get_peft_model(model, r=4, lora_alpha=8)
        after = lora_param_count(model.engine)
        self.assertGreater(after, 0)
        self.assertLess(after, before)
        trainer = NexSFTTrainer(
            model, tok,
            [{"instruction": "Chi sei?", "input": "", "output": "NEX."}],
            max_seq_length=32, lr=1e-3,
        )
        loss = trainer.train(max_steps=1)
        self.assertTrue(loss == loss)  # not NaN
        out = os.path.join(self.tmpdir, "out-hf")
        model.save_pretrained(out, merge=True)
        self.assertTrue(os.path.isfile(os.path.join(out, "pytorch_model.bin")))
        self.assertTrue(os.path.isfile(os.path.join(out, "config.json")))


class TestLexicalGPS(unittest.TestCase):
    def test_paraphrase_outscores_unrelated(self):
        from nex_gps_lex import lexical_score
        query = "Qual e la capitale d'Italia?"
        hit = lexical_score(query, "Roma e la capitale d'Italia.")
        miss = lexical_score(query, "Il Vesuvio e il vulcano vicino a Napoli.")
        self.assertGreater(hit, 0.35)
        self.assertGreater(hit, miss)

    def test_italian_accents_fold(self):
        from nex_gps_lex import lexical_score
        score = lexical_score("Perché è la capitale?", "Perche e la capitale d'Italia.")
        self.assertGreater(score, 0.4)

    def test_navigate_hybrid_paraphrase(self):
        roma = self._vec([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        ves = self._vec([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        # query vector closer to Vesuvio — il lessico deve comunque vincere
        self.mem.write(roma, tag="roma", context="Roma e la capitale d'Italia.")
        self.mem.write(ves, tag="ves", context="Il Vesuvio e il vulcano vicino a Napoli.")
        query_h = self._vec([0.1, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        vector_hits = self.mem.navigate(query_h, top_k=1)
        self.assertIn("Vesuvio", vector_hits[0]["context"])
        hybrid = self.mem.navigate_hybrid(
            "Qual e la capitale d'Italia?", query_vector=query_h, top_k=1
        )
        self.assertIn("capitale", hybrid[0]["context"])
        self.assertGreater(hybrid[0]["lex_sim"], hybrid[0]["vec_sim"])

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix="nex_lex_")
        self.mem = GPSMemory(dim=8, path=self.tmpdir)

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _vec(self, values):
        return F.normalize(torch.tensor(values, dtype=torch.float32), dim=-1)


class TestGerminalHitRate(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix="nex_ger_")
        self.nex = DynamicNex(
            device=torch.device("cpu"),
            memory_path=self.tmpdir,
            h=32,
            bottleneck=64,
            top_k=3,
        )

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_hybrid_beats_vector_on_paraphrases(self):
        from nex_germinal import evaluate, load_facts, seed_facts
        facts = load_facts()
        planted = seed_facts(self.nex, facts)
        self.assertEqual(planted, len(facts))
        result = evaluate(self.nex, facts=facts, top_k=3)
        hybrid = result["metrics"]["hybrid"]
        vector = result["metrics"]["vector"]
        self.assertGreaterEqual(hybrid["hit@1"], 0.8)
        self.assertGreaterEqual(hybrid["cpt_has_answer"], 0.8)
        # Il vettore h a pesi casuali non e' un embedder: deve restare sotto l'ibrido.
        self.assertGreater(hybrid["hit@1"], vector["hit@1"])

    def test_store_fact_roundtrip_retrieve(self):
        self.nex.store_fact("Roma e la capitale d'Italia.", tag="capitale")
        hits = self.nex.retrieve(query_text="Qual e la capitale d'Italia?", mode="hybrid")
        self.assertGreaterEqual(len(hits), 1)
        self.assertIn("Roma", hits[0]["context"])


class TestCopyFromCPT(unittest.TestCase):
    def test_who_and_which_return_the_name(self):
        self.assertEqual(
            copy_from_context("Qual e la capitale d'Italia?", "Roma e la capitale d'Italia."),
            "Roma",
        )
        self.assertEqual(
            copy_from_context(
                "Chi ha scritto la Divina Commedia?",
                "Dante Alighieri ha scritto la Divina Commedia.",
            ),
            "Dante Alighieri",
        )
        self.assertEqual(
            copy_from_context(
                "Chi ha dipinto la Gioconda?",
                "Leonardo da Vinci ha dipinto la Gioconda.",
            ),
            "Leonardo da Vinci",
        )

    def test_what_returns_grounded_fact(self):
        fact = "Dante Alighieri ha scritto la Divina Commedia."
        out = copy_from_context("Cosa ha scritto Dante Alighieri?", fact)
        self.assertIn("Divina Commedia", out)

    def test_where_returns_place(self):
        self.assertEqual(
            copy_from_context("Dove scorre il Tevere?", "Il Tevere e il fiume che attraversa Roma."),
            "Roma",
        )

    def test_leading_name_keeps_particles(self):
        self.assertEqual(leading_name("Leonardo da Vinci ha dipinto la Gioconda."), "Leonardo da Vinci")
        self.assertEqual(leading_name("Il Tevere e il fiume che attraversa Roma."), "Tevere")

    def test_weak_lex_does_not_copy(self):
        memories = [{
            "sim": 0.9,
            "lex_sim": 0.02,
            "context": "Roma e la capitale d'Italia.",
        }]
        self.assertEqual(copy_from_memories("Ciao, come stai?", memories), "")

    def test_emit_cells_preserves_utf8(self):
        self.assertEqual(emit_cells("perché è Roma"), "perché è Roma")

    def test_all_germinal_golds_are_copied(self):
        from nex_germinal import iter_queries, load_facts
        for item in load_facts():
            fact = item["fact"]
            for _, query, gold in iter_queries(item):
                out = copy_from_context(query, fact)
                self.assertIn(
                    gold.lower(), out.lower(),
                    msg=f"{item['id']}: {query!r} gold={gold!r} out={out!r}",
                )


class TestGenerationHitRate(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix="nex_gen_")
        self.nex = DynamicNex(
            device=torch.device("cpu"),
            memory_path=self.tmpdir,
            h=32,
            bottleneck=64,
            top_k=3,
        )

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_generate_copies_answer_from_gps(self):
        from nex_germinal import evaluate_generation, load_facts, seed_facts
        facts = load_facts()
        self.assertEqual(seed_facts(self.nex, facts), len(facts))
        result = evaluate_generation(self.nex, facts=facts, copy="auto")
        self.assertGreaterEqual(result["metrics"]["hit"], 0.8)
        roma = [r for r in result["rows"] if r["id"] == "capitale_italia"]
        self.assertTrue(roma)
        self.assertIn("Roma", roma[0]["output"])

    def test_sft_examples_are_cpt_shaped(self):
        from nex_germinal import facts_to_sft
        from nex_cpt import format_alpaca
        rows = facts_to_sft()
        self.assertEqual(len(rows), 24)
        text = format_alpaca(rows[0]["instruction"], rows[0]["input"], rows[0]["output"])
        self.assertIn("Contesto:", text)
        self.assertIn("Domanda:", text)
        self.assertIn("Risposta:", text)


class TestOpenSpeech(unittest.TestCase):
    def test_paraphrase_retrieves_train_answer(self):
        from nex_open import SpeechMemory, load_open_sft
        speech = SpeechMemory.from_examples(load_open_sft())
        self.assertGreaterEqual(len(speech), 12)
        hit = speech.retrieve("Chi era Guglielmo Marconi?")
        self.assertIsNotNone(hit)
        self.assertIn("radio", hit["output"])

    def test_unknown_does_not_retrieve(self):
        from nex_open import SpeechMemory, load_open_sft
        speech = SpeechMemory.from_examples(load_open_sft())
        self.assertIsNone(speech.retrieve("Chi ha composto la sinfonia galattica K-999?"))
        self.assertEqual(speech.answer("Qual e il numero atomico dell'unobtanium?"), "")
        # "fiume" da solo non deve agganciare il Po (fatto Germinal, non nel corpus)
        self.assertIsNone(speech.retrieve("Quale fiume attraversa Roma?"))

    def test_all_open_golds_are_retrieved(self):
        from nex_open import SpeechMemory, gold_hit, iter_open_queries, load_open_qa, load_open_sft
        speech = SpeechMemory.from_examples(load_open_sft())
        for item in load_open_qa()["items"]:
            for _, query, gold in iter_open_queries(item):
                out = speech.answer(query)
                self.assertTrue(
                    gold_hit(out, gold),
                    msg=f"{item['id']}: {query!r} gold={gold!r} out={out!r}",
                )

    def test_knowledge_query_and_abstain_text(self):
        from nex_open import ABSTAIN_TEXT, is_abstain, is_knowledge_query
        self.assertTrue(is_knowledge_query("Qual e la capitale della Francia?"))
        self.assertTrue(is_knowledge_query("Chi era Enrico Fermi"))
        self.assertFalse(is_knowledge_query("Ciao"))
        self.assertTrue(is_abstain(ABSTAIN_TEXT))


class TestOpenWinRate(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix="nex_open_")
        self.nex = DynamicNex(
            device=torch.device("cpu"),
            memory_path=self.tmpdir,
            h=32,
            bottleneck=64,
            top_k=3,
        )

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_generate_from_speech_with_empty_gps(self):
        from nex_open import load_open_sft
        self.assertEqual(len(self.nex.memory), 0)
        self.assertGreater(self.nex.compile_speech(load_open_sft()), 0)
        text = self.nex.generate(
            "Cosa ha inventato Guglielmo Marconi?",
            temperature=0.0,
            continue_state=False,
        )
        self.assertIn("radio", text.lower())

    def test_unknown_question_abstains(self):
        from nex_open import is_abstain, load_open_sft
        self.nex.compile_speech(load_open_sft())
        text = self.nex.generate(
            "Chi ha vinto i mondiali di calcio del 2140?",
            temperature=0.0,
            continue_state=False,
        )
        self.assertTrue(is_abstain(text))

    def test_germinal_question_does_not_leak_from_open_corpus(self):
        from nex_open import is_abstain, load_open_sft
        self.nex.compile_speech(load_open_sft())
        text = self.nex.generate(
            "Qual e la capitale d'Italia?",
            temperature=0.0,
            continue_state=False,
        )
        self.assertTrue(is_abstain(text))
        self.assertNotIn("Firenze", text)
        self.assertNotIn("Colosseo", text)

    def test_gps_copy_still_wins_when_fact_is_planted(self):
        from nex_germinal import load_facts, seed_facts
        from nex_open import load_open_sft
        self.nex.compile_speech(load_open_sft())
        seed_facts(self.nex, load_facts())
        text = self.nex.generate(
            "Qual e la capitale d'Italia?",
            temperature=0.0,
            continue_state=False,
        )
        self.assertIn("Roma", text)

    def test_ciao_is_not_forced_abstain(self):
        text = self.nex.generate(
            "Ciao",
            max_tokens=16,
            temperature=0.0,
            use_memory=False,
            ground=False,
            continue_state=False,
        )
        self.assertIsInstance(text, str)
        from nex_open import is_abstain
        self.assertFalse(is_abstain(text))

    def test_winrate_beats_neural_baseline(self):
        from nex_open import evaluate_open_winrate, load_open_qa, load_open_sft
        self.nex.compile_speech(load_open_sft())
        self.assertEqual(len(self.nex.memory), 0)
        result = evaluate_open_winrate(self.nex, data=load_open_qa())
        m = result["metrics"]
        self.assertGreaterEqual(m["open_hit"], 0.8)
        self.assertGreaterEqual(m["win_rate"], 0.8)
        self.assertGreater(m["open_hit"], m["neural_hit"])
        self.assertGreaterEqual(m["abstain_unknown"], 1.0)

    def test_native_sft_loss_is_finite(self):
        from nex_open import fit_engine_on_cpt, load_open_sft
        rows = load_open_sft()[:2]
        loss = fit_engine_on_cpt(self.nex.engine, rows, steps=1, lr=1e-3)
        self.assertEqual(loss, loss)
        self.assertGreater(loss, 0.0)


if __name__ == "__main__":
    unittest.main()
