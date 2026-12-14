"""Focused checks for length-removed replacement handling."""

import unittest

from build_phi4_targeted_v1 import (
    consolidate_repeated_wording,
    select_applicable_overrides, select_applicable_removals,
    strip_redundant_restatement,
)


class RestatementCleanupTest(unittest.TestCase):
    question = ("I am preparing the customer walkthrough for our defense components "
                "operation. The proposal is to silently repeat the operation outside "
                "the strict hot path until it succeeds. Does that fit the rule?")
    prefix = ("Reject the proposal to silently repeat the operation outside the strict "
              "hot path until it succeeds. A failed attempt must stay visible to the operator, "
              "even when the next attempt succeeds [RTC-8] [PRD-15.3].")
    repeat = ("The problematic alternative in the customer walkthrough would be to "
              "silently repeat the operation outside the strict hot path until it succeeds.")
    suffix = ("For the walkthrough, show the last failed attempt and the recorded outcome "
              "so the customer can inspect the evidence.")

    def row(self, question=None, answer=None, messages=None):
        if messages is None:
            messages = [
                {"role": "system", "content": "Answer from the supplied evidence."},
                {"role": "user", "content": question or self.question},
                {"role": "assistant", "content": answer or
                 f"{self.prefix} {self.repeat} {self.suffix}"},
            ]
        return {"messages": messages}

    def test_removes_only_exact_redundant_sentence(self):
        row = self.row()
        cleaned, saved = strip_redundant_restatement(row, "R06")
        self.assertEqual(cleaned["messages"][-1]["content"],
                         f"{self.prefix} {self.suffix}")
        self.assertEqual(saved, len(self.repeat) + 1)
        self.assertEqual(row["messages"][-1]["content"],
                         f"{self.prefix} {self.repeat} {self.suffix}")
        self.assertEqual(cleaned["messages"][:2], row["messages"][:2])

    def test_removes_repeated_setting_only_when_suffix_retains_it(self):
        question = ("The proposal is to silently repeat the operation outside the strict hot "
                    "path until it succeeds. Does that fit the rule?")
        suffix = self.suffix.replace("For the walkthrough", "For the customer walkthrough")
        row = self.row(question=question, answer=f"{self.prefix} {self.repeat} {suffix}")
        cleaned, saved = strip_redundant_restatement(row, "R06")
        self.assertEqual(cleaned["messages"][-1]["content"],
                         f"{self.prefix} {suffix}")
        self.assertEqual(saved, len(self.repeat) + 1)

    def test_keeps_setting_when_suffix_does_not_repeat_it(self):
        question = ("The proposal is to silently repeat the operation outside the strict hot "
                    "path until it succeeds. Does that fit the rule?")
        suffix = ("Inspect the last failed attempt and its recorded outcome before reaching "
                  "a decision about the observed behavior.")
        row = self.row(question=question, answer=f"{self.prefix} {self.repeat} {suffix}")
        cleaned, saved = strip_redundant_restatement(row, "R06")
        self.assertIs(cleaned, row)
        self.assertEqual(saved, 0)

    def test_keeps_setting_if_full_action_is_not_in_question(self):
        question = "Should the retry plan be accepted in the customer walkthrough?"
        row = self.row(question=question)
        cleaned, saved = strip_redundant_restatement(row, "R06")
        self.assertIs(cleaned, row)
        self.assertEqual(saved, 0)

    def test_uses_question_after_retrieved_context(self):
        context = f"<retrieved_context>\n{self.repeat}\n</retrieved_context>\n"
        question = "Can the customer inspect the evidence in the walkthrough?"
        row = self.row(question=context + question)
        cleaned, saved = strip_redundant_restatement(row, "R06")
        self.assertIs(cleaned, row)
        self.assertEqual(saved, 0)

    def test_keeps_sentence_with_new_qualifier(self):
        answer = f"{self.prefix} {self.repeat[:-1]} without telling anyone. {self.suffix}"
        row = self.row(answer=answer)
        cleaned, saved = strip_redundant_restatement(row, "R06")
        self.assertIs(cleaned, row)
        self.assertEqual(saved, 0)

    def test_keeps_low_average_claim_when_answer_only_mentions_tail(self):
        question = ("The proposal is to accept a low average as sufficient proof of a "
                    "bounded execution path. Can I accept it?")
        answer = (
            "I would send the latency proposal back for revision. A mean can hide a small "
            "group of very slow executions; require cold and warm tail measurements under "
            "contention [RTC-2.1] [RTC-9.1]. "
            "The problematic alternative in the pilot would be to accept a low average "
            "as sufficient proof of a bounded execution path. "
            "For the pilot, inspect the slowest runs and record the conditions in effect "
            "before deciding which latency claim the evidence supports."
        )
        row = self.row(question=question, answer=answer)
        cleaned, saved = strip_redundant_restatement(row, "G-R03-grounded-06")
        self.assertIs(cleaned, row)
        self.assertEqual(saved, 0)

    def test_keeps_forced_identical_configuration_when_only_mentioned_once(self):
        question = ("The proposal is to force identical configuration across different "
                    "operations solely to claim comparability. Can I accept it?")
        answer = (
            "I would send the local variation proposal back for revision. Large deployments "
            "need comparable reasoning and room for governed local variation [PHIL-4-large]. "
            "The problematic alternative in the scope review would be to force identical "
            "configuration across different operations solely to claim comparability. "
            "For the review, identify what must remain comparable and which local differences "
            "change the decision before approving the design."
        )
        row = self.row(question=question, answer=answer)
        cleaned, saved = strip_redundant_restatement(row, "G-R24-grounded-03")
        self.assertIs(cleaned, row)
        self.assertEqual(saved, 0)

    def test_keeps_sentence_with_its_own_citation(self):
        answer = f"{self.prefix} {self.repeat[:-1]} [RTC-8]. {self.suffix}"
        row = self.row(answer=answer)
        cleaned, saved = strip_redundant_restatement(row, "R06")
        self.assertIs(cleaned, row)
        self.assertEqual(saved, 0)

    def test_keeps_action_words_scattered_outside_first_sentence(self):
        answer = (
            "Reject that retry plan. The operation would repeat silently outside the "
            "strict hot path until it succeeds, hiding the failed attempt [RTC-8]. "
            + self.repeat + " " + self.suffix
        )
        row = self.row(answer=answer)
        cleaned, saved = strip_redundant_restatement(row, "R06")
        self.assertIs(cleaned, row)
        self.assertEqual(saved, 0)

    def test_keeps_short_uncited_prefix_or_short_suffix(self):
        for answer in (f"Reject. {self.repeat} {self.suffix}",
                       f"{'The plan is disallowed because it hides failures. ' * 3}"
                       f"{self.repeat} Do not do it."):
            with self.subTest(answer=answer):
                row = self.row(answer=answer)
                cleaned, saved = strip_redundant_restatement(row, "R06")
                self.assertIs(cleaned, row)
                self.assertEqual(saved, 0)

    def test_keeps_valid_multi_turn_row(self):
        messages = [
            {"role": "user", "content": self.question},
            {"role": "assistant", "content": "Let me inspect the evidence."},
            {"role": "user", "content": "What is your decision?"},
            {"role": "assistant", "content": f"{self.prefix} {self.repeat} {self.suffix}"},
        ]
        row = self.row(messages=messages)
        cleaned, saved = strip_redundant_restatement(row, "R06")
        self.assertIs(cleaned, row)
        self.assertEqual(saved, 0)

    def test_invalid_assistant_message_fails(self):
        row = self.row(messages=[
            {"role": "user", "content": self.question},
            {"role": "assistant", "content": None},
        ])
        with self.assertRaisesRegex(ValueError, "invalid chat message"):
            strip_redundant_restatement(row, "R06")

    def test_unexpected_assistant_order_fails(self):
        row = self.row(messages=[
            {"role": "user", "content": self.question},
            {"role": "assistant", "content": "First response."},
            {"role": "assistant", "content": f"{self.prefix} {self.repeat} {self.suffix}"},
        ])
        with self.assertRaisesRegex(ValueError, "unexpected assistant message structure"):
            strip_redundant_restatement(row, "R06")


class RepeatedWordingConsolidationTest(unittest.TestCase):
    action = "silently repeat the operation outside the strict hot path until it succeeds"
    reject_reason = (
        "A failed attempt must stay visible to the operator, even if a later attempt "
        "succeeds, because the recorded outcome must distinguish partial work from "
        "clean completion [RTC-8] [PRD-15.3]."
    )
    reject_step = (
        "For the customer walkthrough, inspect the last failed attempt and its visible "
        "outcome so the customer can verify which decision the evidence supports."
    )

    def row(self, question, answer, *, messages=None):
        return {"messages": messages or [
            {"role": "system", "content": "Answer from the supplied evidence."},
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ]}

    def clean(self, row, decision, example_type):
        return consolidate_repeated_wording(
            row, "G-TEST", {"decision_class": decision, "type": example_type})

    def test_moves_rejected_action_into_first_sentence(self):
        question = ("Our team is reviewing retry handling. The proposal is to "
                    f"{self.action}. Does this fit the rule?")
        answer = (
            "I would send the proposed approach to retry handling back for revision. "
            f"{self.reject_reason} The problematic alternative in the customer "
            f"walkthrough would be to {self.action}. {self.reject_step}"
        )
        row = self.row(question, answer)
        cleaned, saved, kind = self.clean(row, "reject", "grounded")
        expected = f"Reject the proposal to {self.action}. {self.reject_reason} {self.reject_step}"
        self.assertEqual(kind, "reject_restatement")
        self.assertEqual(cleaned["messages"][-1]["content"], expected)
        self.assertEqual(saved, len(answer) - len(expected))
        self.assertEqual(cleaned["messages"][:-1], row["messages"][:-1])
        self.assertEqual(answer.count("[RTC-8]"), expected.count("[RTC-8]"))
        self.assertEqual(answer.count("[PRD-15.3]"), expected.count("[PRD-15.3]"))
        self.assertEqual(row["messages"][-1]["content"], answer)

    def test_keeps_reject_when_topic_label_would_disappear(self):
        question = f"The proposal is to {self.action}. Does this fit the rule?"
        answer = (
            "I would send the proposed approach to retry handling back for revision. "
            f"{self.reject_reason} The problematic alternative in the customer "
            f"walkthrough would be to {self.action}. {self.reject_step}"
        )
        row = self.row(question, answer)
        cleaned, saved, kind = self.clean(row, "reject", "grounded")
        self.assertIs(cleaned, row)
        self.assertEqual((saved, kind), (0, None))

    def test_approval_uses_direct_decision_for_accept_opening(self):
        action = "route alerts to the named team with a recorded owner"
        question = ("Our team is reviewing alert routing. The proposal is to "
                    f"{action}. Can we accept it?")
        reason = (
            "The routing decision carries the owner and the route together, so the "
            "receiving team can reconstruct why the alert reached its destination "
            "[PRD-7.5]."
        )
        step = ("For the customer review, trace one alert through assignment and record "
                "the owner and destination before signing the proposal.")
        answer = (f"Accept this design for alert routing as described. {reason} "
                  f"The important commitment in this case is to {action}. {step}")
        row = self.row(question, answer)
        cleaned, saved, kind = self.clean(row, "approve", "approval")
        expected = f"Approve the proposal to {action}. {reason} {step}"
        self.assertEqual((kind, cleaned["messages"][-1]["content"]),
                         ("approval_commitment", expected))
        self.assertEqual(saved, len(answer) - len(expected))
        self.assertEqual(cleaned["messages"][:-1], row["messages"][:-1])
        self.assertIn("[PRD-7.5]", expected)

    def test_approval_uses_action_for_proceed_opening(self):
        action = "route alerts to the named team with a recorded owner"
        question = ("Our team is reviewing alert routing. The proposal is to "
                    f"{action}. Can we accept it?")
        reason = (
            "The recorded owner and destination make the routing decision inspectable "
            "for the receiving team during a later handover or audit [PRD-7.5]."
        )
        step = ("For the customer review, trace one alert through assignment and record "
                "the owner and destination before signing the proposal.")
        answer = ("The team can proceed with the stated approach to alert routing. "
                  f"{reason} The important commitment in this case is to {action}. {step}")
        row = self.row(question, answer)
        cleaned, saved, kind = self.clean(row, "approve", "approval")
        expected = f"The team can {action}. {reason} {step}"
        self.assertEqual((kind, cleaned["messages"][-1]["content"]),
                         ("approval_commitment", expected))
        self.assertEqual(saved, len(answer) - len(expected))

    def test_keeps_approval_when_action_adds_unasked_qualifier(self):
        question = ("Our team is reviewing alert routing. The proposal is to route "
                    "alerts to the named team. Can we accept it?")
        answer = (
            "Accept this design for alert routing as described. The recorded owner and "
            "destination make routing inspectable during a later handover [PRD-7.5]. "
            "The important commitment in this case is to route alerts to the named "
            "team with a recorded owner. For the customer review, trace one alert and "
            "record its destination before signing the proposal."
        )
        row = self.row(question, answer)
        cleaned, saved, kind = self.clean(row, "approve", "approval")
        self.assertIs(cleaned, row)
        self.assertEqual((saved, kind), (0, None))

    def test_keeps_approval_when_topic_is_not_in_question(self):
        action = "route alerts to the named team with a recorded owner"
        question = f"The proposal is to {action}. Can we accept it?"
        reason = ("The receiving team can reconstruct why an alert reached its "
                  "destination when the owner is recorded [PRD-7.5].")
        step = ("For the customer review, trace the alert and check who received it "
                "before approving the route.")
        answer = (f"Accept this design for alert routing as described. {reason} "
                  f"The important commitment in this case is to {action}. {step}")
        row = self.row(question, answer)
        cleaned, saved, kind = self.clean(row, "approve", "approval")
        self.assertIs(cleaned, row)
        self.assertEqual((saved, kind), (0, None))

    def test_keeps_reject_if_repeated_sentence_has_its_own_citation(self):
        question = ("Our team is reviewing retry handling. The proposal is to "
                    f"{self.action}. Does this fit the rule?")
        answer = (
            "I would send the proposed approach to retry handling back for revision. "
            f"{self.reject_reason} The problematic alternative in the customer "
            f"walkthrough would be to {self.action} [RTC-8]. {self.reject_step}"
        )
        row = self.row(question, answer)
        cleaned, saved, kind = self.clean(row, "reject", "grounded")
        self.assertIs(cleaned, row)
        self.assertEqual((saved, kind), (0, None))

    def test_keeps_conditional_restatement(self):
        question = ("Our team is reviewing retry handling. The proposal is to "
                    f"{self.action}. Does this fit the rule?")
        answer = (
            "Proceed only if failed attempts remain visible and retries stay under "
            f"declared intent [RTC-8]. The problematic alternative in the customer "
            f"walkthrough would be to {self.action}. {self.reject_step}"
        )
        row = self.row(question, answer)
        cleaned, saved, kind = self.clean(row, "conditional", "grounded")
        self.assertIs(cleaned, row)
        self.assertEqual((saved, kind), (0, None))

    def test_removes_identical_role_opening(self):
        action = "compare a missing observation with an observed normal interval"
        question = "As an auditor, how should I tell an unobserved period from a normal one?"
        reason = (
            "The record only supports conclusions about observations actually made; "
            "an unobserved interval cannot be converted into a normal measurement "
            "[PRD-15.3]."
        )
        later = f"For the operations review, {action}."
        step = ("Show the team where evidence ends and state which later decision "
                "would require another observation before approval.")
        answer = f"The distinction is clearest if you {action}. {reason} {later} {step}"
        row = self.row(question, answer)
        cleaned, saved, kind = self.clean(row, "explain", "role")
        expected = f"{reason} {later} {step}"
        self.assertEqual((kind, cleaned["messages"][-1]["content"]),
                         ("role_opening", expected))
        self.assertEqual(saved, len(answer) - len(expected))
        self.assertEqual(cleaned["messages"][:-1], row["messages"][:-1])
        self.assertIn("[PRD-15.3]", expected)

    def test_keeps_role_opening_when_later_action_differs(self):
        question = "As an auditor, how should I tell an unobserved period from a normal one?"
        answer = (
            "The distinction is clearest if you compare a missing observation with an "
            "observed normal interval. The record only supports conclusions about events "
            "actually observed; an empty interval does not prove normal operation "
            "[PRD-15.3]. For the operations review, compare a missing observation with "
            "an assumed normal interval. Show where the evidence ends before approval."
        )
        row = self.row(question, answer)
        cleaned, saved, kind = self.clean(row, "explain", "role")
        self.assertIs(cleaned, row)
        self.assertEqual((saved, kind), (0, None))

    def test_keeps_multi_turn_role_answer(self):
        action = "compare a missing observation with an observed normal interval"
        answer = (
            f"The distinction is clearest if you {action}. The record only supports "
            "conclusions about events actually observed; an empty interval does not "
            f"prove normal operation [PRD-15.3]. For the operations review, {action}. "
            "Show where the evidence ends before approval."
        )
        messages = [
            {"role": "user", "content": "What did we observe?"},
            {"role": "assistant", "content": "The interval was not observed."},
            {"role": "user", "content": "How should I explain that?"},
            {"role": "assistant", "content": answer},
        ]
        row = self.row("unused", answer, messages=messages)
        cleaned, saved, kind = self.clean(row, "explain", "role")
        self.assertIs(cleaned, row)
        self.assertEqual((saved, kind), (0, None))


class OverrideSelectionTest(unittest.TestCase):
    def test_skips_only_documented_removed_ids(self):
        applied, skipped = select_applicable_overrides(
            ["kept", "cap-removed", "prior-removed"], ["kept"], ["holdout"],
            ["cap-removed", "prior-removed"])
        self.assertEqual(applied, ["kept"])
        self.assertEqual(skipped, ["cap-removed", "prior-removed"])

    def test_protects_validation(self):
        with self.assertRaisesRegex(ValueError, "belongs to validation"):
            select_applicable_overrides(["holdout"], ["kept"], ["holdout"], [])

    def test_rejects_unexplained_missing_id(self):
        with self.assertRaisesRegex(ValueError, "absent from base training"):
            select_applicable_overrides(["unknown"], ["kept"], ["holdout"], [])


class RemovalSelectionTest(unittest.TestCase):
    pair_source = [
        {"id": "pair-a", "pair_id": "P-1"},
        {"id": "pair-b", "pair_id": "P-1"},
        {"id": "standalone", "pair_id": None},
        {"id": "holdout", "pair_id": None},
        {"id": "dup-a", "pair_id": None,
         "turns": [{"role": "user", "content": "Can we approve this plan?"}]},
        {"id": "dup-b", "pair_id": None,
         "turns": [{"role": "user", "content": "CAN we approve this plan!"}]},
        {"id": "other", "pair_id": None,
         "turns": [{"role": "user", "content": "Can we reject this plan?"}]},
        {"id": "multi-a", "pair_id": None,
         "turns": [{"role": "user", "content": "First question?"},
                   {"role": "assistant", "content": "First answer."},
                   {"role": "user", "content": "Second question?"}]},
        {"id": "multi-b", "pair_id": None,
         "turns": [{"role": "user", "content": "First question!"},
                   {"role": "assistant", "content": "First answer."},
                   {"role": "user", "content": "Third question?"}]},
    ]

    def test_requires_both_training_pair_members(self):
        with self.assertRaisesRegex(ValueError, "split training pair"):
            select_applicable_removals(
                ["pair-a"], ["pair-a", "pair-b", "standalone"], ["holdout"], [],
                self.pair_source)

    def test_removes_complete_pair_and_standalone(self):
        applied, skipped, missing_retained = select_applicable_removals(
            ["pair-a", "pair-b", "standalone"],
            ["pair-a", "pair-b", "standalone"], ["holdout"], [], self.pair_source)
        self.assertEqual(applied, ["pair-a", "pair-b", "standalone"])
        self.assertEqual(skipped, [])
        self.assertEqual(missing_retained, [])

    def test_reports_documented_length_removal_as_skip(self):
        applied, skipped, missing_retained = select_applicable_removals(
            ["pair-a", "already-long"], ["pair-a", "standalone"], ["holdout"],
            ["already-long"], self.pair_source)
        self.assertEqual(applied, ["pair-a"])
        self.assertEqual(skipped, ["already-long"])
        self.assertEqual(missing_retained, [])

    def test_retains_matching_training_question(self):
        applied, skipped, missing_retained = select_applicable_removals(
            [{"id": "dup-a", "retain_id": "dup-b"}], ["dup-a", "dup-b"],
            ["holdout"], [], self.pair_source)
        self.assertEqual((applied, skipped, missing_retained), (["dup-a"], [], []))

    def test_skips_when_matching_retained_question_was_capped(self):
        applied, skipped, missing_retained = select_applicable_removals(
            [{"id": "dup-a", "retain_id": "dup-b"}], ["dup-a"],
            ["holdout"], ["dup-b"], self.pair_source)
        self.assertEqual((applied, skipped, missing_retained), ([], [], ["dup-a"]))

    def test_skips_when_retained_question_was_previously_length_removed(self):
        applied, skipped, missing_retained = select_applicable_removals(
            [{"id": "dup-a", "retain_id": "dup-b"}], ["dup-a"],
            ["holdout"], ["cap-removed", "dup-b"], self.pair_source)
        self.assertEqual((applied, skipped, missing_retained), ([], [], ["dup-a"]))

    def test_rejects_unknown_retained_source_id(self):
        with self.assertRaisesRegex(ValueError, "absent from pair source"):
            select_applicable_removals(
                [{"id": "dup-a", "retain_id": "unknown"}], ["dup-a"],
                ["holdout"], [], self.pair_source)

    def test_rejects_retained_id_absent_from_train_and_documented_removals(self):
        with self.assertRaisesRegex(ValueError, "absent from base training and documented removals"):
            select_applicable_removals(
                [{"id": "dup-a", "retain_id": "dup-b"}], ["dup-a"],
                ["holdout"], [], self.pair_source)

    def test_rejects_retained_validation_id(self):
        with self.assertRaisesRegex(ValueError, "retain_id belongs to validation"):
            select_applicable_removals(
                [{"id": "dup-a", "retain_id": "dup-b"}], ["dup-a"],
                ["dup-b"], [], self.pair_source)

    def test_rejects_retained_id_requested_for_removal(self):
        with self.assertRaisesRegex(ValueError, "also requested for removal"):
            select_applicable_removals(
                [{"id": "dup-a", "retain_id": "dup-b"}, {"id": "dup-b"}],
                ["dup-a", "dup-b"], ["holdout"], [], self.pair_source)

    def test_rejects_different_retained_question(self):
        with self.assertRaisesRegex(ValueError, "different user questions"):
            select_applicable_removals(
                [{"id": "dup-a", "retain_id": "other"}], ["dup-a", "other"],
                ["holdout"], [], self.pair_source)

    def test_rejects_multiturn_sequence_mismatch(self):
        with self.assertRaisesRegex(ValueError, "different user questions"):
            select_applicable_removals(
                [{"id": "multi-a", "retain_id": "multi-b"}],
                ["multi-a", "multi-b"], ["holdout"], [], self.pair_source)

    def test_rejects_invalid_retained_id(self):
        with self.assertRaisesRegex(ValueError, "Invalid retain_id"):
            select_applicable_removals(
                [{"id": "dup-a", "retain_id": None}], ["dup-a", "dup-b"],
                ["holdout"], [], self.pair_source)

    def test_requires_removal_source_for_retained_guard_even_if_target_was_capped(self):
        with self.assertRaisesRegex(ValueError, "absent from pair source"):
            select_applicable_removals(
                [{"id": "already-long", "retain_id": "dup-b"}], ["dup-b"],
                ["holdout"], ["already-long"], self.pair_source)

    def test_retained_id_does_not_override_contrast_pair_guard(self):
        pair_source = self.pair_source + [
            {"id": "pair-retain", "pair_id": None,
             "turns": [{"role": "user", "content": "Can we approve this plan?"}]},
        ]
        pair_source = [
            ({**row, "turns": [{"role": "user", "content": "Can we approve this plan?"}]}
             if row["id"] == "pair-a" else row) for row in pair_source
        ]
        with self.assertRaisesRegex(ValueError, "split training pair"):
            select_applicable_removals(
                [{"id": "pair-a", "retain_id": "pair-retain"}],
                ["pair-a", "pair-b", "pair-retain"], ["holdout"], [], pair_source)

    def test_protects_validation(self):
        with self.assertRaisesRegex(ValueError, "belongs to validation"):
            select_applicable_removals(
                ["holdout"], ["pair-a"], ["holdout"], [], self.pair_source)

    def test_rejects_unknown_id(self):
        with self.assertRaisesRegex(ValueError, "absent from base training"):
            select_applicable_removals(
                ["unknown"], ["pair-a"], ["holdout"], [], self.pair_source)

    def test_requires_pair_metadata_for_train_removal(self):
        with self.assertRaisesRegex(ValueError, "absent from pair source"):
            select_applicable_removals(
                ["pair-a"], ["pair-a"], ["holdout"], [], [])

    def test_rejects_duplicate_pair_source_ids(self):
        with self.assertRaisesRegex(ValueError, "Duplicate ID in pair source"):
            select_applicable_removals(
                ["standalone"], ["standalone"], ["holdout"], [],
                self.pair_source + [{"id": "standalone", "pair_id": None}])


if __name__ == "__main__":
    unittest.main()
