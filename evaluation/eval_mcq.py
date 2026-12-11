"""MCQ accuracy: questions written from the ground-truth BEV, answered from the predicted BEV.

For each sample in a Talk2BEV-Base folder (see data/format.md), the question model writes
multiple-choice questions from scene/answer_gt.json, and the answer model answers each one
from scene/answer_pred_both.json. An answer is correct when its option letter matches.

    export OPENAI_API_KEY=...        # and OPENAI_ORG_ID if you use one
    python eval_mcq.py --data_path <talk2bev-base-folder>
"""
import argparse
import json
import os

from chatgptinterface import ChatGPTInteface, QUESTION_TYPES, format_mcq, parse_choice, parse_questions

DROP_KEYS = ("matched_coords", "annotation", "matched_point")


def load_scene(path):
    objs = json.load(open(path))
    return [{k: v for k, v in obj.items() if k not in DROP_KEYS} for obj in objs]


def evaluate(question_model, answer_model, data_path, num_questions, gt_json, pred_json, log_path):
    rows = []
    errors = 0
    for sample in sorted(os.listdir(data_path)):
        scene = os.path.join(data_path, sample, "scene")
        gt_path, pd_path = os.path.join(scene, gt_json), os.path.join(scene, pred_json)
        if not (os.path.exists(gt_path) and os.path.exists(pd_path)):
            continue
        gt, pred = load_scene(gt_path), load_scene(pd_path)

        for qntype in QUESTION_TYPES:
            try:
                questions = parse_questions(question_model.generate_question(gt, question_type=qntype, num_questions=num_questions))
            except Exception as e:  # API error: count it, keep going
                print(f"[{sample} {qntype}] question generation failed: {e}")
                errors += 1
                continue
            if not questions:
                print(f"[{sample} {qntype}] no parseable questions")
                errors += 1
                continue

            for q in questions:
                try:
                    reply = answer_model.generate_conversation(pred, format_mcq(q), conversation_type="MCQ")
                except Exception as e:
                    print(f"[{sample} {qntype}] answering failed: {e}")
                    errors += 1
                    continue
                choice = parse_choice(reply, letters="".join(sorted(q["options"])))
                rows.append({
                    "sample": sample,
                    "type": qntype,
                    "question": format_mcq(q),
                    "correct": q["answer"],
                    "reply": reply,
                    "chosen": choice,
                    "is_correct": choice == q["answer"],
                })

    if log_path:
        import csv

        with open(log_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["sample", "type", "question", "correct", "reply", "chosen", "is_correct"])
            writer.writeheader()
            writer.writerows(rows)

    if not rows:
        raise SystemExit(f"No questions answered ({errors} failures). Check --data_path and your API key.")
    print(f"Questions answered: {len(rows)}  (failed calls or unparseable outputs: {errors})")
    for qntype in QUESTION_TYPES:
        sub = [r["is_correct"] for r in rows if r["type"] == qntype]
        if sub:
            print(f"  {qntype:<20} {sum(sub) / len(sub):.3f}  ({len(sub)} questions)")
    print(f"MCQ Accuracy: \t{sum(r['is_correct'] for r in rows) / len(rows):.3f}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_path", required=True, help="Talk2BEV-Base folder")
    parser.add_argument("--question_model", default="gpt-4", help="model that writes questions from the GT BEV")
    parser.add_argument("--answer_model", default="gpt-4", help="model that answers from the predicted BEV")
    parser.add_argument("--num_questions", type=int, default=10, help="questions per type per sample")
    parser.add_argument("--gt_json", default="answer_gt.json")
    parser.add_argument("--pred_json", default="answer_pred_both.json")
    parser.add_argument("--log", default="logs.csv", help="per-question log ('' to skip)")
    args = parser.parse_args()

    evaluate(
        ChatGPTInteface(model_name=args.question_model),
        ChatGPTInteface(model_name=args.answer_model),
        args.data_path, args.num_questions, args.gt_json, args.pred_json, args.log,
    )


if __name__ == "__main__":
    main()
