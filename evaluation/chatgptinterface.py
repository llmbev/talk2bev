"""Prompts and a small OpenAI client for Talk2BEV evaluation (openai>=1.0)."""
import json
import re

# question types to ask
QUESTION_TYPES = ["SPATIAL_REASONING", "INSTANCE_ATTRIBUTE", "INSTANCE_COUNTING", "VISUAL_REASONING"]

# to generate per type
NUM_PER_TYPE = 10

JSONS_LIMIT = 1000

# example conversation to prompt GPT
EXAMPLE_MCQ = "Here is an example\
    What is our planet's name?\
        A. Earth\
        B. Sun\
        C. Mars\
        D. Jupyter\
        \n\n \
        Answer: A. Earth"

# scene data format
SCENE_FORMAT = {
    "object_id": "ID of the object (the ego-vehicle is 0)",
    "bev_centroid": "2D coordinates of the center of the object, in meters",
    "bev_area": "2D area of the object, in square meters",
    "matched_cam": "the camera that sees the object",
    "<model>_crop_brief": "A brief caption describing the object.",
    "<model>_crop_lights1, <model>_crop_lights2": "Whether the object's indicators are on, and whether its front or rear is seen.",
    "<model>_crop_text": "Any text written on the object.",
    "<model>_bg_description, <model>_bg_unusual": "A description of the background around the object, and anything unusual in it.",
    "<model>_bg_weather": "Weather and time of day of the scene",
}

# question context
QUESTION_CONTEXT = {
  "SPATIAL_REASONING": "The questions should be about spatial relations between two objects. The question should be mainly based on the coordinates of the two objects. To answer the question, one should find the two mentioned objects, and find their relative spatial relation to answer the question.",
  "INSTANCE_ATTRIBUTE": "The questions should be about the attribute of a certain object, such as its color, shape or fine-grained type. Do not use the object ID in the question.",
  "INSTANCE_COUNTING": "The questions should involve the number of appearance of a certain object. Start with 'How many ....'. The choices of the question should be numbers. To answer the question, one should find and count all of the mentioned objects in the image. Make sure the options are far apart.",
  "VISUAL_REASONING": "Create complex questions beyond describing the scene. The questions should aid the user who is driving the ego-vehicle. To answer such question, one should first understanding the visual content, then based on the background knowledge or reasoning, either explain why the things are happening that way, or provide guides and help to user's request. Make the question challenging by not including the visual content details in the question so that the user needs to reason about that first. Do not use the object ID in the question. Do not mention the coordinates."
}

# question generation format
QUESTION_FORMAT = {
   "question_number": "Please give the question number of this question.",
   "question": "Please give the question.",
   "options": "this should be a list of options",
   "correct_option": "this should be the correct options",
}

# answer format - spatial operators
ANSWER_FORMAT = {
   "inferred_query": "your interpretation of the user query in a succinct form",
   "relevant_objects": "python list of all relevant object ids for the user query",
   "query_achievable": "whether or not the user-specified query is achievable using the objects and descriptions provided in the scene.",
   "spatial_reasoning_functions": "If the query needs calling one or more spatial reasoning functions, this field contains a list of function calls that conform to the API above. Else, this field contains an empty list.",
   "explanation": "A brief explanation of what the relevant objects, and how it addresses the task."
}

# spatial operators
SPATIAL_OPERATORS_LIST = [
	"filter_front(list_of_objects, object_id) : Within the the list of objects, it returns the list of objects to front of the object with id as object_id",
	"filter_left(list_of_objects, object_id) : Within the the list of objects, it returns the list of objects to left of the object with id as object_id",
	"filter_right(list_of_objects, object_id) : Within the the list of objects, it returns the list of objects to right of the object with id as object_id",
	"filter_rear(list_of_objects, object_id) : Within the the list of objects, it returns the list of objects to rear of the object with id as object_id",
	"find_distance(list_of_objects, object_id_1, object_id_2) : Within the the list of objects, it returns the distance within 2 objects object_id_1 and object_id_2",
	"find_objects_within_distance(list_of_objects, object_id, distance) : Within the the list of objects, it returns the list of objects within distance to the object with id object_id",
    "get_k_closest_objects(list_of_objects, object_id, k) : Within the the list of objects, it returns the list of k closest objects to the object with id object_id",
    "get_k_farthest_objects(list_of_objects, object_id, k) : Within the the list of objects, it gets the k farthest objects to the object with id object_id",
    "filter_objects_with_tag(list_of_objects, object_id, tagname, d) : Within the the list of objects, it finds the objects which have tag as tagname and are within d distance to the object with id object_id",
    "filter_color(list_of_objects, object_id, colorname, d): Within the the list of objects, itfinds the objects which have color as colorname and are within d distance to the object with id object_id",
    "filter_size(list_of_objects, object_id, distance, min_size, max_size): Within the the list of objects, itfinds the objects which have size between min_size and max_size and are within d distance to the object with id object_id"
]

MCQ_JSON_FORMAT = '[{"question": "...", "options": {"A": "...", "B": "...", "C": "...", "D": "..."}, "answer": "A"}, ...]'


def setup_question_generation(question_type, num_questions=NUM_PER_TYPE):
    message = f"You will be given, as input a 2D road scene in Bird's Eye View, as a list. The ego-vehicle is at (0, 0) facing along the positive Y-axis; positive X is to its right. Each entry in the list describes one object in the scene, with the following fields: \
    \n{str(SCENE_FORMAT)}\n\
    Once you have parsed the JSON and are ready to generate question about the scene, Create {num_questions} distinct multi-choice question about the scene, and provide the choices and answer. Each question should have 4 options, out of which only 1 should be correct. Do not use the object ID in the question. Do not mention the coordinates. "
    message += QUESTION_CONTEXT[question_type]
    return {
        "role": "system",
        "content": message
        + "\nNOTE: DO NOT ask simple questions like 'What is the central object in the scene?', or 'What is the color of the car?'."
        + f"\nOutput ONLY a JSON list, one entry per question, in this form: {MCQ_JSON_FORMAT}. "
        + "`answer` is the letter of the correct option. Use double quotes so the list parses as JSON.",
    }


def parse_questions(text):
    """Parse the question generator's output into [{"question", "options", "answer"}], skipping malformed entries."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end == -1:
        return []
    try:
        items = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return []
    questions = []
    for item in items:
        if not isinstance(item, dict):
            continue
        options, answer = item.get("options"), str(item.get("answer", "")).strip().upper()[:1]
        if isinstance(item.get("question"), str) and isinstance(options, dict) and answer in options:
            questions.append({"question": item["question"], "options": options, "answer": answer})
    return questions


def format_mcq(question):
    return question["question"] + "\n" + "\n".join(f"{k}. {v}" for k, v in sorted(question["options"].items()))


def parse_choice(text, letters="ABCD"):
    """First standalone option letter in a model's answer ("B", "B.", "(B) ...", "Answer: B"), else None."""
    match = re.search(rf"\b([{letters}])\b", text.strip().upper())
    return match.group(1) if match else None

def add_conversation_context(conversation_type):
    if conversation_type == "MCQ":
        return  "The user will then begin to ask Multiple Choice Questions, and the task is to answer various user queries about the scene. For each question, answer with just one correct option. Output only the letter of the correct option. Do not give any explanation"

    if conversation_type == "SPATIAL":
        return  f"The user will then begin to ask questions, and the task is to answer various user queries about the scene. These questions will involve spatial reasoning. To assist with such queries, we have the following available functions:.\
                    {str(SPATIAL_OPERATORS_LIST)}\
                    For each user question, respond with a JSON dictionary with the following fields:\
                    {str(ANSWER_FORMAT)}\
                    The Object ID of ego-vehicle is 0. Only output this JSON. Do not output any explanation."

def setup_conversation(conversation_type="MCQ"):
    message = f"You will be given, as input a 2D road scene in Bird's Eye View, as a list. The ego-vehicle is at (0,0) facing along the positive Y-axis; positive X is to its right. Each entry in the list describes one object in the scene, with the following fields: \
                    \n\n {str(SCENE_FORMAT)}  \n\n  \
                Once you have parsed the JSON and are ready to answer questions about the scene, please wait for the user to input JSON."
    message += add_conversation_context(conversation_type)
    return {
        "role": "system",
        "content": message
    }

class ChatGPTInteface:
    """Thin wrapper over the OpenAI chat API. Reads OPENAI_API_KEY (and OPENAI_ORG_ID) from the environment
    unless api_key / organization are given. Methods return the reply text."""

    def __init__(self, api_key=None, organization=None, model_name="gpt-4", client=None) -> None:
        if client is None:
            from openai import OpenAI

            client = OpenAI(api_key=api_key, organization=organization)
        self.client = client
        self.model_name = model_name

    def _chat(self, system_message, user_content, max_tokens):
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[system_message, {"role": "user", "content": user_content}],
            temperature=0,
            max_tokens=max_tokens,
        )
        return response.choices[0].message.content or ""

    def generate_question(self, data, question_type="SPATIAL_REASONING", num_questions=NUM_PER_TYPE):
        return self._chat(setup_question_generation(question_type, num_questions), json.dumps(data), max_tokens=2048)

    def generate_conversation(self, data, question, conversation_type="MCQ"):
        return self._chat(
            setup_conversation(conversation_type),
            json.dumps(data) + ". The question is as follows \n" + str(question),
            max_tokens=256 if conversation_type == "MCQ" else 1024,
        )
