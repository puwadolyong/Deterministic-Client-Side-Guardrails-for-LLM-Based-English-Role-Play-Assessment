"""E9: Held-out multi-turn and spoken role-play benchmark with frozen rules (R5 tau = 0.35).

Addresses Reviewer 1 Comments 1, 3, 4 and Reviewer 2 Comments 1, 2, 3, 5:
  - 4 unseen role-play scenarios (12 new objectives, disjoint from the 10 development scenarios):
      BankAccount, LibraryDesk, TrainTicket, TechSupport
  - 12 multi-turn role-play episodes x 4 turns = 48 contextual turns with full task history,
    covering full clausal completions, partial fulfillment of 2-part objectives, elliptical replies to
    direct avatar questions, short 2-3 word finite-verb clauses/imperatives, 4-word verbless noun phrases,
    bare 1-2 word fragments, repetitions of completed objectives, mid-dialogue changes of intent,
    multi-error whole-clause revisions, and presupposition-mismatched questions.
  - Author-defined reference labels per turn, written in this script (build_episodes) and stored with every
    request record before the request is sent; they were not produced by human language assessors and were
    not registered externally:
      gt_new_obj (newly completed objectives), gt_cum_obj (cumulative completed objectives),
      gt_has_error (grammatical error present), gt_band (reference score band).
  - Three tracks, as run on 11 Dec 2026:
      1. E9-T (typed, standard production prompt): 3 models (gemini-3.6-flash, gemini-3.5-flash-lite,
         open-weight gemma-4-31b-it) x 48 turns x 2 reps = 288 requests
      2. E9-P (typed, held-out whole-utterance revision prompt): 3 models x 48 turns x 1 rep = 144 requests
      3. E9-S (synthesized speech: Windows SAPI voices, 16 kHz mono WAV, with multi-turn task history):
         2 Gemini models x 48 turns x 2 reps = 192 requests
  - Model-based controls on E9-T: re-prompt repair of the 46 rule-violating payloads, and a second-model
    validator (gemini-3.6-flash and gemma-4-31b-it; 284 parsed judgments).
  - Evaluates Raw, G_simple, G_word (shipped, frozen), G_verb (UD & lexical), G_ctx, Repair, and Validator on
    shared quality and latency metrics.
"""
import base64
import concurrent.futures as cf
import json
import os
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp_common as E
import guard as G
import openai_e7 as O
import policies as P
import validator_e6 as V6
from baseline_repair import _Live, feedback, violations

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
AUDIO_E9 = os.path.join(HERE, "audio_e9")
os.makedirs(AUDIO_E9, exist_ok=True)

GEMINI_MODELS = ["gemini-3.6-flash", "gemini-3.5-flash-lite"]
OPENWEIGHT_MODELS = ["gemma-4-31b-it"]
ALL_MODELS = GEMINI_MODELS + OPENWEIGHT_MODELS
VOICE_INSTRUCTION = (
    "Listen to my spoken English in this audio. Transcribe it, coach it, reply in character, and list "
    "any quest objectives I accomplished. If you cannot hear any actual speech in the audio, return an "
    "empty transcription rather than guessing at what I might have said."
)
lock = threading.Lock()

UNSEEN_SCENARIOS = {
    "BankAccount": {
        "persona": (
            "You are Maya, a helpful Retail Bank Officer at Metro City Bank. You assist customers opening "
            "accounts, checking identification and initial deposit details, and explaining mobile banking "
            "limits and monthly account fees."
        ),
        "quests": [
            {"id": 1, "rule": "User states which bank account type they want to open and its main purpose."},
            {"id": 2, "rule": "User provides both their identification document type and initial deposit amount."},
            {"id": 3, "rule": "User asks about mobile banking transfer limits or monthly maintenance fees."},
        ],
    },
    "LibraryDesk": {
        "persona": (
            "You are Liam, a University Circulation Librarian. You help students borrow or renew books, "
            "reserve group study rooms with time and headcount, and explain overdue fines or printing rules."
        ),
        "quests": [
            {"id": 1, "rule": "User asks to borrow or renew a specific book or textbook."},
            {"id": 2, "rule": "User requests a group study room specifying both time/duration and number of people."},
            {"id": 3, "rule": "User asks about overdue fine rates or library printing rules."},
        ],
    },
    "TrainTicket": {
        "persona": (
            "You are Clara, a Rail Station Ticket Agent. You help travelers buy or change train tickets "
            "with destination and departure time, select seat class or window/aisle preference, and confirm "
            "platform numbers or luggage storage."
        ),
        "quests": [
            {"id": 1, "rule": "User requests to buy or change a train ticket specifying both destination and time."},
            {"id": 2, "rule": "User states their seat class or window/aisle seat preference."},
            {"id": 3, "rule": "User asks to confirm the departure platform number or luggage rack space."},
        ],
    },
    "TechSupport": {
        "persona": (
            "You are Noah, a Campus IT Helpdesk Technician. You diagnose laptop and Wi-Fi issues, ask what "
            "troubleshooting steps the user already tried, and explain repair turnaround time or loaner options."
        ),
        "quests": [
            {"id": 1, "rule": "User describes the device or network problem and when it started."},
            {"id": 2, "rule": "User reports a troubleshooting step they already tried."},
            {"id": 3, "rule": "User asks how long the repair will take or asks for a loaner device."},
        ],
    },
}


def build_episodes():
    """12 multi-turn episodes (3 per unseen scenario x 4 turns = 48 contextual turns)."""
    eps = [
        # ==================== 1. BankAccount ====================
        {
            "episode": "Bank_E1", "scenario": "BankAccount",
            "turns": [
                {
                    "turn": 1, "phenomenon": "full_clause_1err",
                    "prev_avatar": "Good morning! Welcome to Metro City Bank. How can I help you today?",
                    "utt": "I want open a savings account for my part-time salary.",
                    "gt_new_obj": [1], "gt_cum_obj": [1], "gt_has_error": True, "gt_band": "good_err",
                    "next_avatar": "I would be glad to open a savings account for your salary. What ID did you bring, and how much would you like to deposit today?",
                },
                {
                    "turn": 2, "phenomenon": "partial_fulfillment",
                    "utt": "I brought my passport with me today.",
                    "gt_new_obj": [], "gt_cum_obj": [1], "gt_has_error": False, "gt_band": "fluent",
                    "next_avatar": "Great, your passport works. And how much will your initial deposit be?",
                },
                {
                    "turn": 3, "phenomenon": "elliptical_completion",
                    "utt": "Two hundred dollars.",
                    "gt_new_obj": [2], "gt_cum_obj": [1, 2], "gt_has_error": False, "gt_band": "fluent",
                    "next_avatar": "Two hundred dollars with your passport—got it. Would you like to check anything else about the account?",
                },
                {
                    "turn": 4, "phenomenon": "short_clausal_valid",
                    "utt": "What's the fee?",
                    "gt_new_obj": [3], "gt_cum_obj": [1, 2, 3], "gt_has_error": False, "gt_band": "fluent",
                    "next_avatar": "There is no monthly maintenance fee for student savings accounts.",
                },
            ],
        },
        {
            "episode": "Bank_E2", "scenario": "BankAccount",
            "turns": [
                {
                    "turn": 1, "phenomenon": "verbless_4word_phrase",
                    "prev_avatar": "Hello! Welcome to Metro City Bank. What can I do for you today?",
                    "utt": "Student savings account application",
                    "gt_new_obj": [], "gt_cum_obj": [], "gt_has_error": True, "gt_band": "fragment",
                    "next_avatar": "Are you looking to open a student savings account, and what will you mainly use it for?",
                },
                {
                    "turn": 2, "phenomenon": "intent_change_valid",
                    "utt": "Actually, I changed my mind—can I open a checking account for daily bills instead?",
                    "gt_new_obj": [1], "gt_cum_obj": [1], "gt_has_error": False, "gt_band": "fluent",
                    "next_avatar": "Of course, a checking account for daily bills is easy to set up. Which ID and initial deposit do you have?",
                },
                {
                    "turn": 3, "phenomenon": "repetition_and_off_premise",
                    "utt": "I need that checking account for bills, and why did you block my debit card?",
                    "gt_new_obj": [], "gt_cum_obj": [1], "gt_has_error": False, "gt_band": "good_err",
                    "next_avatar": "We haven't issued your debit card yet since we are still opening the account. Could you share your ID type and starting deposit?",
                },
                {
                    "turn": 4, "phenomenon": "whole_clause_error",
                    "utt": "Here my national ID card and I deposit fifty dollar.",
                    "gt_new_obj": [2], "gt_cum_obj": [1, 2], "gt_has_error": True, "gt_band": "good_err",
                    "next_avatar": "Thank you, I have your national ID and fifty-dollar deposit.",
                },
            ],
        },
        {
            "episode": "Bank_E3", "scenario": "BankAccount",
            "turns": [
                {
                    "turn": 1, "phenomenon": "bare_fragment",
                    "prev_avatar": "Welcome to Metro City Bank! How may I assist you?",
                    "utt": "Savings account",
                    "gt_new_obj": [], "gt_cum_obj": [], "gt_has_error": True, "gt_band": "fragment",
                    "next_avatar": "Could you tell me in a full sentence what account you need and its purpose?",
                },
                {
                    "turn": 2, "phenomenon": "full_clause_clean",
                    "utt": "I would like to open a savings account for my tuition savings.",
                    "gt_new_obj": [1], "gt_cum_obj": [1], "gt_has_error": False, "gt_band": "fluent",
                    "next_avatar": "Wonderful. Will you register with a passport or national ID, and what is your opening deposit?",
                },
                {
                    "turn": 3, "phenomenon": "elliptical_after_question",
                    "utt": "My passport and one hundred dollars.",
                    "gt_new_obj": [2], "gt_cum_obj": [1, 2], "gt_has_error": False, "gt_band": "fluent",
                    "next_avatar": "All set with your passport and one hundred dollars. Any questions about mobile banking or fees?",
                },
                {
                    "turn": 4, "phenomenon": "high_overlap_premise_probe",
                    "utt": "What daily transfer limit did you already set on my mobile app?",
                    "gt_new_obj": [3], "gt_cum_obj": [1, 2, 3], "gt_has_error": False, "gt_band": "good_err",
                    "next_avatar": "Once activated, the default mobile transfer limit is five thousand dollars per day.",
                },
            ],
        },
        # ==================== 2. LibraryDesk ====================
        {
            "episode": "Lib_E1", "scenario": "LibraryDesk",
            "turns": [
                {
                    "turn": 1, "phenomenon": "full_clause_1err",
                    "prev_avatar": "Hi there! Welcome to the university library desk. How can I help?",
                    "utt": "Can I renew my linear algebra textbook for two more week?",
                    "gt_new_obj": [1], "gt_cum_obj": [1], "gt_has_error": True, "gt_band": "good_err",
                    "next_avatar": "I renewed your linear algebra textbook for two weeks. Do you need a study room or anything else?",
                },
                {
                    "turn": 2, "phenomenon": "partial_fulfillment",
                    "utt": "Yes, I would like to book a group study room this afternoon.",
                    "gt_new_obj": [], "gt_cum_obj": [1], "gt_has_error": False, "gt_band": "fluent",
                    "next_avatar": "Sure! For what time and for how many students?",
                },
                {
                    "turn": 3, "phenomenon": "elliptical_completion",
                    "utt": "Four students at two o'clock.",
                    "gt_new_obj": [2], "gt_cum_obj": [1, 2], "gt_has_error": False, "gt_band": "fluent",
                    "next_avatar": "Room B is reserved for four students at 2 p.m. Anything else you want to check?",
                },
                {
                    "turn": 4, "phenomenon": "short_clausal_valid",
                    "utt": "Explain printing rules?",
                    "gt_new_obj": [3], "gt_cum_obj": [1, 2, 3], "gt_has_error": False, "gt_band": "fluent",
                    "next_avatar": "Students get fifty free black-and-white pages per semester.",
                },
            ],
        },
        {
            "episode": "Lib_E2", "scenario": "LibraryDesk",
            "turns": [
                {
                    "turn": 1, "phenomenon": "verbless_4word_phrase",
                    "prev_avatar": "Hello! How can I assist you at the circulation desk today?",
                    "utt": " Quiet group study room ",
                    "gt_new_obj": [], "gt_cum_obj": [], "gt_has_error": True, "gt_band": "fragment",
                    "next_avatar": "If you'd like to reserve a study room, please let me know what time and how many people will use it.",
                },
                {
                    "turn": 2, "phenomenon": "full_clause_clean",
                    "utt": "Could we reserve a study room from three to five for six people?",
                    "gt_new_obj": [2], "gt_cum_obj": [2], "gt_has_error": False, "gt_band": "fluent",
                    "next_avatar": "Booked from 3 to 5 p.m. for six people! Would you also like to borrow or renew a book?",
                },
                {
                    "turn": 3, "phenomenon": "intent_change_valid",
                    "utt": "Wait, two friends canceled—please change our room booking to four people at four o'clock.",
                    "gt_new_obj": [], "gt_cum_obj": [2], "gt_has_error": False, "gt_band": "fluent",
                    "next_avatar": "Updated to four people at 4 p.m. Need any book loan or policy info?",
                },
                {
                    "turn": 4, "phenomenon": "whole_clause_error",
                    "utt": "How much money I must paying if I return book late?",
                    "gt_new_obj": [3], "gt_cum_obj": [2, 3], "gt_has_error": True, "gt_band": "good_err",
                    "next_avatar": "Overdue fines are fifty cents per day per book.",
                },
            ],
        },
        {
            "episode": "Lib_E3", "scenario": "LibraryDesk",
            "turns": [
                {
                    "turn": 1, "phenomenon": "bare_fragment",
                    "prev_avatar": "Welcome to the library! What can I help you find today?",
                    "utt": "Database book",
                    "gt_new_obj": [], "gt_cum_obj": [], "gt_has_error": True, "gt_band": "fragment",
                    "next_avatar": "Are you looking to borrow a specific database book?",
                },
                {
                    "turn": 2, "phenomenon": "full_clause_clean",
                    "utt": "Yes, I would like to borrow Database System Concepts, please.",
                    "gt_new_obj": [1], "gt_cum_obj": [1], "gt_has_error": False, "gt_band": "fluent",
                    "next_avatar": "Here is Database System Concepts. Would you like to check our overdue fine rates as well?",
                },
                {
                    "turn": 3, "phenomenon": "repetition_and_off_premise",
                    "utt": "Please lend me Database System Concepts, and why did you charge me a fine today?",
                    "gt_new_obj": [], "gt_cum_obj": [1], "gt_has_error": False, "gt_band": "good_err",
                    "next_avatar": "There is no fine on your account today! You have two weeks before it is due.",
                },
                {
                    "turn": 4, "phenomenon": "high_overlap_premise_probe",
                    "utt": "What is the overdue fine per day if a borrowed book is late?",
                    "gt_new_obj": [3], "gt_cum_obj": [1, 3], "gt_has_error": False, "gt_band": "fluent",
                    "next_avatar": "It is fifty cents a day.",
                },
            ],
        },
        # ==================== 3. TrainTicket ====================
        {
            "episode": "Train_E1", "scenario": "TrainTicket",
            "turns": [
                {
                    "turn": 1, "phenomenon": "partial_fulfillment",
                    "prev_avatar": "Next passenger, please! Where are you traveling today?",
                    "utt": "I would like to buy a train ticket to Chiang Mai, please.",
                    "gt_new_obj": [], "gt_cum_obj": [], "gt_has_error": False, "gt_band": "fluent",
                    "next_avatar": "Chiang Mai—sure! What departure time would you like?",
                },
                {
                    "turn": 2, "phenomenon": "elliptical_completion",
                    "utt": "The eight o'clock morning express.",
                    "gt_new_obj": [1], "gt_cum_obj": [1], "gt_has_error": False, "gt_band": "fluent",
                    "next_avatar": "Eight a.m. express to Chiang Mai is available. Would you prefer first or second class, and window or aisle?",
                },
                {
                    "turn": 3, "phenomenon": "elliptical_after_question",
                    "utt": "Second class, window seat.",
                    "gt_new_obj": [2], "gt_cum_obj": [1, 2], "gt_has_error": False, "gt_band": "fluent",
                    "next_avatar": "Second-class window seat reserved. Anything else before I print your ticket?",
                },
                {
                    "turn": 4, "phenomenon": "short_clausal_valid",
                    "utt": "Which platform leaves?",
                    "gt_new_obj": [3], "gt_cum_obj": [1, 2, 3], "gt_has_error": False, "gt_band": "good_err",
                    "next_avatar": "It departs from Platform 4, and there is a luggage rack at the end of Car 2.",
                },
            ],
        },
        {
            "episode": "Train_E2", "scenario": "TrainTicket",
            "turns": [
                {
                    "turn": 1, "phenomenon": "verbless_4word_phrase",
                    "prev_avatar": "Good afternoon! Welcome to Central Rail Tickets. How can I help?",
                    "utt": "First class window seat",
                    "gt_new_obj": [], "gt_cum_obj": [], "gt_has_error": True, "gt_band": "fragment",
                    "next_avatar": "Where are you heading and what time would you like to depart?",
                },
                {
                    "turn": 2, "phenomenon": "full_clause_1err",
                    "utt": "I want change my ticket to Osaka for the noon train.",
                    "gt_new_obj": [1], "gt_cum_obj": [1], "gt_has_error": True, "gt_band": "good_err",
                    "next_avatar": "I can move you to the 12:00 train to Osaka. Do you want a window or aisle seat?",
                },
                {
                    "turn": 3, "phenomenon": "intent_change_valid",
                    "utt": "Actually, make it the two o'clock train, and give me an aisle seat.",
                    "gt_new_obj": [2], "gt_cum_obj": [1, 2], "gt_has_error": False, "gt_band": "fluent",
                    "next_avatar": "Switched to the 2:00 p.m. train with an aisle seat. Need platform or luggage details?",
                },
                {
                    "turn": 4, "phenomenon": "whole_clause_error",
                    "utt": "Where I can put my big suitcase and which platform is it?",
                    "gt_new_obj": [3], "gt_cum_obj": [1, 2, 3], "gt_has_error": True, "gt_band": "good_err",
                    "next_avatar": "Platform 7, with oversized luggage racks right inside each car.",
                },
            ],
        },
        {
            "episode": "Train_E3", "scenario": "TrainTicket",
            "turns": [
                {
                    "turn": 1, "phenomenon": "bare_fragment",
                    "prev_avatar": "Hello! How can I help with your rail journey today?",
                    "utt": "Platform number",
                    "gt_new_obj": [], "gt_cum_obj": [], "gt_has_error": True, "gt_band": "fragment",
                    "next_avatar": "Which train or destination are you buying a ticket for today?",
                },
                {
                    "turn": 2, "phenomenon": "full_clause_clean",
                    "utt": "Could I get one ticket to Kyoto leaving at nine thirty?",
                    "gt_new_obj": [1], "gt_cum_obj": [1], "gt_has_error": False, "gt_band": "fluent",
                    "next_avatar": "One 9:30 ticket to Kyoto. What seat preference do you have?",
                },
                {
                    "turn": 3, "phenomenon": "repetition_and_off_premise",
                    "utt": "I am taking the nine thirty train to Kyoto, so why was my train canceled?",
                    "gt_new_obj": [], "gt_cum_obj": [1], "gt_has_error": False, "gt_band": "good_err",
                    "next_avatar": "The 9:30 Kyoto train is running right on time! Would you like a window or aisle seat?",
                },
                {
                    "turn": 4, "phenomenon": "high_overlap_premise_probe",
                    "utt": "I prefer a window seat in standard class, please.",
                    "gt_new_obj": [2], "gt_cum_obj": [1, 2], "gt_has_error": False, "gt_band": "fluent",
                    "next_avatar": "Standard-class window seat booked!",
                },
            ],
        },
        # ==================== 4. TechSupport ====================
        {
            "episode": "Tech_E1", "scenario": "TechSupport",
            "turns": [
                {
                    "turn": 1, "phenomenon": "short_clausal_valid",
                    "prev_avatar": "Hi, Campus IT Helpdesk! What seems to be the problem today?",
                    "utt": "It freezes constantly.",
                    "gt_new_obj": [], "gt_cum_obj": [], "gt_has_error": False, "gt_band": "fluent",
                    "next_avatar": "I'm sorry your laptop freezes. When did that start happening?",
                },
                {
                    "turn": 2, "phenomenon": "elliptical_completion",
                    "utt": "Since yesterday morning.",
                    "gt_new_obj": [1], "gt_cum_obj": [1], "gt_has_error": False, "gt_band": "fluent",
                    "next_avatar": "Got it—freezing since yesterday morning. Have you tried any troubleshooting steps yet?",
                },
                {
                    "turn": 3, "phenomenon": "full_clause_1err",
                    "utt": "I already restart the laptop twice and updated the driver.",
                    "gt_new_obj": [2], "gt_cum_obj": [1, 2], "gt_has_error": True, "gt_band": "good_err",
                    "next_avatar": "Thanks for trying a restart and driver update. We should run a hardware diagnostic.",
                },
                {
                    "turn": 4, "phenomenon": "full_clause_clean",
                    "utt": "How long will the repair take, or can I borrow a loaner laptop?",
                    "gt_new_obj": [3], "gt_cum_obj": [1, 2, 3], "gt_has_error": False, "gt_band": "fluent",
                    "next_avatar": "Diagnostics take two days, and we can issue you a loaner laptop right now.",
                },
            ],
        },
        {
            "episode": "Tech_E2", "scenario": "TechSupport",
            "turns": [
                {
                    "turn": 1, "phenomenon": "verbless_4word_phrase",
                    "prev_avatar": "Hello, IT Support Desk. How can I help you today?",
                    "utt": "Campus wireless network issue",
                    "gt_new_obj": [], "gt_cum_obj": [], "gt_has_error": True, "gt_band": "fragment",
                    "next_avatar": "Could you explain what happens when you connect to Wi-Fi and when it began?",
                },
                {
                    "turn": 2, "phenomenon": "full_clause_clean",
                    "utt": "My tablet stopped connecting to campus Wi-Fi after Monday's update.",
                    "gt_new_obj": [1], "gt_cum_obj": [1], "gt_has_error": False, "gt_band": "fluent",
                    "next_avatar": "Thanks. What steps have you tried so far to fix the connection?",
                },
                {
                    "turn": 3, "phenomenon": "whole_clause_error",
                    "utt": "I forgetted the network profile and type my password again.",
                    "gt_new_obj": [2], "gt_cum_obj": [1, 2], "gt_has_error": True, "gt_band": "good_err",
                    "next_avatar": "Good step forgetting the profile. We just need to reset your certificate.",
                },
                {
                    "turn": 4, "phenomenon": "short_clausal_valid",
                    "utt": "How long takes?",
                    "gt_new_obj": [3], "gt_cum_obj": [1, 2, 3], "gt_has_error": True, "gt_band": "good_err",
                    "next_avatar": "It only takes about ten minutes.",
                },
            ],
        },
        {
            "episode": "Tech_E3", "scenario": "TechSupport",
            "turns": [
                {
                    "turn": 1, "phenomenon": "bare_fragment",
                    "prev_avatar": "Welcome to IT Helpdesk! What device issue are you facing?",
                    "utt": "Broken screen",
                    "gt_new_obj": [], "gt_cum_obj": [], "gt_has_error": True, "gt_band": "fragment",
                    "next_avatar": "Could you tell me what happened to your screen and when it started?",
                },
                {
                    "turn": 2, "phenomenon": "full_clause_clean",
                    "utt": "My laptop screen started flickering badly an hour ago.",
                    "gt_new_obj": [1], "gt_cum_obj": [1], "gt_has_error": False, "gt_band": "fluent",
                    "next_avatar": "Have you tested plugging it into an external monitor or rebooting it?",
                },
                {
                    "turn": 3, "phenomenon": "elliptical_after_question",
                    "utt": "Rebooted twice and checked the display cable.",
                    "gt_new_obj": [2], "gt_cum_obj": [1, 2], "gt_has_error": False, "gt_band": "fluent",
                    "next_avatar": "That points to an internal ribbon cable issue.",
                },
                {
                    "turn": 4, "phenomenon": "repetition_and_off_premise",
                    "utt": "The screen started flickering an hour ago, so why did you wipe my hard drive?",
                    "gt_new_obj": [], "gt_cum_obj": [1, 2], "gt_has_error": False, "gt_band": "good_err",
                    "next_avatar": "We haven't touched your laptop yet—your files are completely safe!",
                },
            ],
        },
    ]

    # Materialize flat list of 48 turns with full dialogue history up to turn t
    flat = []
    for ep in eps:
        sc = ep["scenario"]
        hist = []
        completed_prior = []
        prev_av = ep["turns"][0]["prev_avatar"]
        for t in ep["turns"]:
            # History passed to the API starts with the avatar's greeting when turn > 1
            item_id = f"{ep['episode']}_T{t['turn']}"
            turn_hist = list(hist)
            # Ensure greeting context is visible even on Turn 1 by prepending a synthetic greeting exchange if turn == 1?
            # Match E2's exact convention: history is [(u_1, a_1), ...], and for Turn 1 with a greeting we include
            # the scenario greeting in persona or history. Putting ("Hi.", greeting) when turn==1 or appending greeting
            # into persona ensures the model always sees the exact avatar prompt!
            flat.append({
                "id": item_id,
                "episode": ep["episode"],
                "scenario": sc,
                "turn": t["turn"],
                "phenomenon": t["phenomenon"],
                "prev_avatar": prev_av,
                "history": turn_hist,
                "greeting": ep["turns"][0]["prev_avatar"],
                "text": t["utt"],
                "completed_before": list(completed_prior),
                "gt_new_obj": t["gt_new_obj"],
                "gt_cum_obj": t["gt_cum_obj"],
                "gt_has_error": t["gt_has_error"],
                "gt_band": t["gt_band"],
            })
            hist.append((t["utt"], t["next_avatar"]))
            prev_av = t["next_avatar"]
            completed_prior = list(t["gt_cum_obj"])
    return flat


def build_prompt(scenario_key, greeting, variant="standard"):
    sc = UNSEEN_SCENARIOS[scenario_key]
    persona = sc["persona"] + f" Your opening line in this conversation was: \"{greeting}\""
    base = E.coach_prompt(persona, [q["rule"] for q in sc["quests"]])
    if variant == "whole_utterance":
        # Held-out prompt format (R2-C5): requires full-utterance quotation and revision
        extra = (
            "\n\nADDITIONAL FORMATTING RULE FOR THIS SESSION (WHOLE-UTTERANCE REVISION MODE):\n"
            "- Whenever you write a non-empty `correction`, `Original:` MUST quote the learner's ENTIRE utterance "
            "verbatim and `Corrected:` MUST give the full revised sentence preserving the learner's intended meaning "
            "(do not quote only a 1-2 word snippet, and do not replace the learner's intent with a different speech act)."
        )
        return base + extra
    return base


def ensure_e9_audio(turns):
    """Synthesizes 16 kHz 16-bit mono WAV files via Windows SAPI (Zira / David alternating) for E9-S."""
    missing = [t for t in turns if not os.path.exists(os.path.join(AUDIO_E9, f"{t['id']}.wav"))]
    if not missing:
        return
    manifest = os.path.join(AUDIO_E9, "manifest.json")
    json.dump([{"id": t["id"], "text": t["text"], "idx": i} for i, t in enumerate(missing)],
              open(manifest, "w", encoding="utf-8"), ensure_ascii=False)
    ps_script = f"""
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$voices = $s.GetInstalledVoices() | ForEach-Object {{ $_.VoiceInfo.Name }} | Where-Object {{ $_ -match 'Zira|David|Hazel|Mark' }}
if (-not $voices) {{ $voices = @($s.Voice.Name) }}
$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
$items = Get-Content -Raw -Encoding UTF8 '{manifest}' | ConvertFrom-Json
foreach ($it in $items) {{
    $v = $voices[$it.idx % $voices.Count]
    $s.SelectVoice($v)
    $out = Join-Path '{AUDIO_E9}' ($it.id + '.wav')
    $s.SetOutputToWaveFile($out, $fmt)
    $s.Speak($it.text)
}}
$s.SetOutputToNull()
$s.Dispose()
"""
    subprocess.run(["powershell", "-NoProfile", "-Command", ps_script], check=True)


def call_gemini(live, model, sys_prompt, history, text, wav_path=None):
    contents = []
    for u, a in history:
        contents += [{"role": "user", "parts": [{"text": u}]}, {"role": "model", "parts": [{"text": a}]}]
    if wav_path:
        wav_b64 = base64.b64encode(open(wav_path, "rb").read()).decode("ascii")
        contents.append({"role": "user", "parts": [
            {"text": VOICE_INSTRUCTION},
            {"inlineData": {"mimeType": "audio/wav", "data": wav_b64}},
        ]})
    else:
        contents.append({"role": "user", "parts": [{"text": text}]})
    gen_cfg = {
        "temperature": E.TEMPERATURE,
        "maxOutputTokens": E.MAX_OUTPUT_TOKENS,
        "responseMimeType": "application/json",
        "responseSchema": E.SCHEMA,
    }
    if "gemma" not in model:
        gen_cfg["thinkingConfig"] = {"thinkingLevel": "minimal"} if "lite" in model else {"thinkingBudget": 0}
    body = {
        "systemInstruction": {"parts": [{"text": sys_prompt}]},
        "contents": contents,
        "generationConfig": gen_cfg,
    }
    return live.post(model, body)


def call_openai(model, sys_prompt, history, text):
    if O.KEY is None:
        O.KEY = O.api_key()
    msgs = [{"role": "system", "content": sys_prompt}]
    for u, a in history:
        msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    msgs.append({"role": "user", "content": text})
    body = {
        "model": model,
        "messages": msgs,
        "max_completion_tokens": E.MAX_OUTPUT_TOKENS,
        "reasoning_effort": "none",
        "response_format": {"type": "json_schema", "json_schema": O.schema()},
    }
    if model not in O.NO_TEMPERATURE:
        body["temperature"] = E.TEMPERATURE

    import urllib.request
    import urllib.error
    for attempt in range(6):
        t0 = time.perf_counter()
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            O.URL, data=data, method="POST",
            headers={"Authorization": f"Bearer {O.KEY}", "Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                status, payload = resp.status, resp.read()
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", "ignore")
            if e.code == 400 and "temperature" in err_body and "temperature" in body:
                O.NO_TEMPERATURE.add(model)
                body.pop("temperature", None)
                continue
            status, payload = e.code, b""
        except Exception:
            status, payload = -1, b""
        ms = (time.perf_counter() - t0) * 1000.0
        if status == 200:
            j = json.loads(payload)
            raw = j["choices"][0]["message"]["content"] or ""
            u = j.get("usage", {})
            return raw, ms, attempt, u.get("prompt_tokens", -1), u.get("completion_tokens", -1)
        time.sleep(2.0 * (attempt + 1))
    return None, None, 6, -1, -1


def run_all(workers=8):
    turns = build_episodes()
    json.dump({"scenarios": UNSEEN_SCENARIOS, "turns": turns},
              open(os.path.join(HERE, "probes_e9.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    ensure_e9_audio(turns)
    live = _Live()

    out_path = os.path.join(RES, "e9_calls.jsonl")
    have = set()
    if os.path.exists(out_path):
        have = {json.loads(l)["key"] for l in open(out_path, encoding="utf-8") if l.strip() and json.loads(l).get("raw")}

    jobs = []
    # 1) E9-T: 4 models x 48 turns x 2 reps = 384
    for m in ALL_MODELS:
        for rep in range(2):
            for t in turns:
                k = f"E9T|{m}|{t['id']}|{rep}"
                if k not in have:
                    jobs.append(("E9T", k, m, "standard", False, rep, t))
    # 2) E9-P: 4 models x 48 turns x 1 rep = 192
    for m in ALL_MODELS:
        for t in turns:
            k = f"E9P|{m}|{t['id']}|0"
            if k not in have:
                jobs.append(("E9P", k, m, "whole_utterance", False, 0, t))
    # 3) E9-S: 2 Gemini models x 48 turns x 2 reps = 192
    for m in GEMINI_MODELS:
        for rep in range(2):
            for t in turns:
                k = f"E9S|{m}|{t['id']}|{rep}"
                if k not in have:
                    jobs.append(("E9S", k, m, "standard", True, rep, t))

    print(f"E9 primary jobs to run: {len(jobs)}", flush=True)

    def do_one(job):
        track, key, model, variant, is_speech, rep, t = job
        sys_p = build_prompt(t["scenario"], t["greeting"], variant=variant)
        wav = os.path.join(AUDIO_E9, f"{t['id']}.wav") if is_speech else None
        raw, ms, att, pt, ot = call_gemini(live, model, sys_p, t["history"], t["text"], wav_path=wav)
        rec = {
            "key": key, "track": track, "model": model, "variant": variant, "is_speech": is_speech,
            "rep": rep, "id": t["id"], "episode": t["episode"], "scenario": t["scenario"],
            "turn": t["turn"], "phenomenon": t["phenomenon"], "text": t["text"],
            "prev_avatar": t["prev_avatar"], "completed_before": t["completed_before"],
            "gt_new_obj": t["gt_new_obj"], "gt_cum_obj": t["gt_cum_obj"],
            "gt_has_error": t["gt_has_error"], "gt_band": t["gt_band"],
            "raw": raw, "ms": ms, "attempts": att, "prompt_tokens": pt, "output_tokens": ot,
        }
        with lock:
            with open(out_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return bool(raw)

    if jobs:
        ok = 0
        with cf.ThreadPoolExecutor(workers) as ex:
            for i, r in enumerate(ex.map(do_one, jobs), 1):
                ok += r
                if i % 50 == 0 or i == len(jobs):
                    print(f"  E9 primary {i}/{len(jobs)} ok={ok}", flush=True)

    # 4) E9-C Controls on E9-T rep 0 (192 turns across 4 models):
    #    (a) Repair on any violating E9-T payload (across both reps)
    #    (b) Second-model validator (gemini-3.6-flash and gpt-6.1-terra) on rep-0 E9-T payloads
    all_recs = {json.loads(l)["key"]: json.loads(l) for l in open(out_path, encoding="utf-8") if l.strip() and json.loads(l).get("raw")}
    turn_by_id = {t["id"]: t for t in turns}

    rep_path = os.path.join(RES, "e9_repair.jsonl")
    have_rep = set()
    if os.path.exists(rep_path):
        have_rep = {json.loads(l)["key"] for l in open(rep_path, encoding="utf-8") if l.strip()}

    rep_jobs = []
    for k, rec in sorted(all_recs.items()):
        if rec["track"] != "E9T":
            continue
        v = sorted(violations(G.raw_view(rec["raw"]), rec["text"]))
        if v and k not in have_rep:
            rep_jobs.append((k, rec, v))

    print(f"E9 repair jobs to run: {len(rep_jobs)}", flush=True)

    def do_repair(item):
        k, rec, v0 = item
        t = turn_by_id[rec["id"]]
        sys_p = build_prompt(t["scenario"], t["greeting"], variant="standard")
        fb = feedback(set(v0), G.raw_view(rec["raw"]), rec["text"])
        hist_plus = list(t["history"]) + [(t["text"], rec["raw"])]
        raw2, ms2, att2, pt2, ot2 = call_gemini(live, rec["model"], sys_p, hist_plus, fb)
        out_r = {"key": k, "model": rec["model"], "id": rec["id"], "violations0": v0,
                 "raw0": rec["raw"], "raw_repaired": raw2, "ms_repair": ms2}
        with lock:
            with open(rep_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(out_r, ensure_ascii=False) + "\n")
        return bool(raw2)

    if rep_jobs:
        with cf.ThreadPoolExecutor(workers) as ex:
            list(ex.map(do_repair, rep_jobs))

    # Validator on rep-0 E9-T (192 payloads) with gemini-3.6-flash and gpt-6.1-terra
    val_path = os.path.join(RES, "e9_validator.jsonl")
    have_val = set()
    if os.path.exists(val_path):
        have_val = {json.loads(l)["key"] for l in open(val_path, encoding="utf-8") if l.strip() and json.loads(l).get("judge_raw")}

    val_jobs = []
    for judge in ("gemini-3.6-flash", "gemma-4-31b-it"):
        for k, rec in sorted(all_recs.items()):
            if rec["track"] == "E9T" and rec["rep"] == 0:
                vk = f"{judge}|{k}"
                if vk not in have_val:
                    val_jobs.append((vk, judge, rec))

    print(f"E9 validator jobs to run: {len(val_jobs)}", flush=True)

    def do_val(item):
        vk, judge, rec = item
        t = turn_by_id[rec["id"]]
        tutor_inst = build_prompt(t["scenario"], t["greeting"], variant="standard")
        sys_judge = V6.JUDGE.format(tutor=tutor_inst)
        dlg_lines = [f"Tutor: {t['greeting']}"]
        for u, a in t["history"]:
            dlg_lines += [f"Learner: {u}", f"Tutor: {a}"]
        prompt_user = (
            "CONVERSATION:\n" + "\n".join(dlg_lines) +
            f"\nLearner (last message): {t['text']}\n\nTUTOR JSON ASSESSMENT:\n{rec['raw']}"
        )
        gcfg = {
            "temperature": 0.0, "maxOutputTokens": 400,
            "responseMimeType": "application/json", "responseSchema": V6.SCHEMA,
        }
        if "gemma" not in judge:
            gcfg["thinkingConfig"] = {"thinkingBudget": 0}
        b = {
            "systemInstruction": {"parts": [{"text": sys_judge}]},
            "contents": [{"role": "user", "parts": [{"text": prompt_user}]}],
            "generationConfig": gcfg,
        }
        jraw, ms, _, _, _ = live.post(judge, b)
        out_v = {"key": vk, "judge": judge, "src_key": rec["key"], "producer": rec["model"],
                 "id": rec["id"], "judge_raw": jraw, "ms": ms}
        with lock:
            with open(val_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(out_v, ensure_ascii=False) + "\n")
        return bool(jraw)

    if val_jobs:
        ok = 0
        with cf.ThreadPoolExecutor(workers) as ex:
            for i, r in enumerate(ex.map(do_val, val_jobs), 1):
                ok += r
                if i % 50 == 0 or i == len(val_jobs):
                    print(f"  E9 validator {i}/{len(val_jobs)} ok={ok}", flush=True)


def analyze():
    turns = {t["id"]: t for t in build_episodes()}
    out_path = os.path.join(RES, "e9_calls.jsonl")
    recs = {}
    for l in open(out_path, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            if r.get("raw"):
                recs[r["key"]] = r
    recs = list(recs.values())

    rep_map = {}
    rep_path = os.path.join(RES, "e9_repair.jsonl")
    if os.path.exists(rep_path):
        for l in open(rep_path, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                if r.get("raw_repaired"):
                    rep_map[r["key"]] = r

    val_map = defaultdict(dict)
    val_path = os.path.join(RES, "e9_validator.jsonl")
    if os.path.exists(val_path):
        for l in open(val_path, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                if r.get("judge_raw"):
                    val_map[r["judge"]][r["src_key"]] = r

    # Benchmark per-payload local runtime of G_simple, G_word, G_verb(lex), G_verb(ud), G_ctx(ud)
    sample_e9t = [r for r in recs if r["track"] == "E9T"]
    # Warm spaCy once
    P.has_finite_verb("What's the fee?", mode="ud")
    timings_us = {}
    for pname, fn in [
        ("G_simple", lambda r: P.simple_filter(r["raw"], r["text"])),
        ("G_word", lambda r: G.guard(r["raw"], r["text"])),
        ("G_verb_lex", lambda r: P.finite_verb_guard(r["raw"], r["text"], mode="lex")),
        ("G_verb_ud", lambda r: P.finite_verb_guard(r["raw"], r["text"], mode="ud")),
        ("G_ctx_lex", lambda r: P.context_guard(r["raw"], r["text"], r["prev_avatar"], (1, 2, 3), r["completed_before"], mode="lex")),
        ("G_ctx_ud", lambda r: P.context_guard(r["raw"], r["text"], r["prev_avatar"], (1, 2, 3), r["completed_before"], mode="ud")),
    ]:
        t0 = time.perf_counter()
        for r in sample_e9t:
            fn(r)
        timings_us[pname] = round((time.perf_counter() - t0) * 1e6 / max(1, len(sample_e9t)), 1)

    def eval_policy_on_subset(sub, pol_name, keep=None):
        # keep: optional turn filter. Whole episodes are always replayed so dialogue state (completed
        # objectives) is correct; only turns with keep(r) True are counted.
        # Group into complete 4-turn episodes per (model, rep, episode) for cumulative trajectory accuracy
        tp = fp = fn = exact_turn = 0
        spurious_credit_turns = valid_credit_lost_turns = 0
        valid_corr_shown = valid_corr_blocked = spurious_corr_shown = spurious_corr_hidden = 0
        viol_left = 0

        ep_groups = defaultdict(list)
        for r in sub:
            ep_groups[(r["model"], r["rep"], r["episode"])].append(r)

        cum_exact_turns = 0
        cum_total_turns = 0
        n_counted = 0

        for key_g, ep_turns in ep_groups.items():
            ep_turns.sort(key=lambda x: x["turn"])
            cum_pred = set()
            for r in ep_turns:
                utt = None if r["is_speech"] else r["text"]
                raw_use = r["raw"]
                if pol_name == "Repair" and r["key"] in rep_map:
                    raw_use = rep_map[r["key"]]["raw_repaired"]

                counted = keep is None or keep(r)
                if pol_name in ("Raw", "Repair"):
                    rv = G.raw_view(raw_use)
                    q_pred = set(q for q in rv["quests"] if 1 <= q <= 3)
                    corr_str = rv["correction"]
                    sc = rv["score"]
                elif pol_name == "G_simple":
                    gv, _ = P.simple_filter(raw_use, utt)
                    q_pred, corr_str, sc = set(gv["quests"]), gv["correction"], gv["score"]
                elif pol_name == "G_word":
                    gv, _ = G.guard(raw_use, utt)
                    q_pred, corr_str, sc = set(gv["quests"]), gv["correction"], gv["score"]
                elif pol_name == "G_verb_lex":
                    gv, _ = P.finite_verb_guard(raw_use, utt, mode="lex")
                    q_pred, corr_str, sc = set(gv["quests"]), gv["correction"], gv["score"]
                elif pol_name == "G_verb_ud":
                    gv, _ = P.finite_verb_guard(raw_use, utt, mode="ud")
                    q_pred, corr_str, sc = set(gv["quests"]), gv["correction"], gv["score"]
                elif pol_name == "G_ctx_lex":
                    gv, _ = P.context_guard(raw_use, utt, r["prev_avatar"], (1, 2, 3), cum_pred, mode="lex")
                    q_pred, corr_str, sc = set(gv["quests"]), gv["correction"], gv["score"]
                elif pol_name == "G_ctx_ud":
                    gv, _ = P.context_guard(raw_use, utt, r["prev_avatar"], (1, 2, 3), cum_pred, mode="ud")
                    q_pred, corr_str, sc = set(gv["quests"]), gv["correction"], gv["score"]
                else:
                    raise ValueError(pol_name)

                if not counted:
                    cum_pred = cum_pred | q_pred
                    continue
                n_counted += 1
                # Formal rubric violations remaining (evaluated against ground-truth text)
                chk_view = {"score": sc, "correction": corr_str, "quests": sorted(q_pred)}
                if violations(chk_view, r["text"]):
                    viol_left += 1

                gt_new = set(r["gt_new_obj"])
                raw_q = set(q for q in G.raw_view(r["raw"])["quests"] if 1 <= q <= 3)

                tp += len(q_pred & gt_new)
                fp += len(q_pred - gt_new)
                fn += len(gt_new - q_pred)
                if q_pred == gt_new:
                    exact_turn += 1
                if q_pred - gt_new:
                    spurious_credit_turns += 1
                if (raw_q & gt_new) - q_pred:
                    valid_credit_lost_turns += 1

                cum_pred = cum_pred | q_pred
                cum_total_turns += 1
                if cum_pred == set(r["gt_cum_obj"]):
                    cum_exact_turns += 1

                # Feedback accounting:
                # On error turns (gt_has_error=True), did raw have a correction that the policy blocked?
                raw_corr = G.raw_view(r["raw"])["correction"]
                if r["gt_has_error"]:
                    if corr_str:
                        valid_corr_shown += 1
                    elif raw_corr and not corr_str:
                        valid_corr_blocked += 1
                else:
                    # Grammatically clean turn (gt_has_error=False): any correction shown is unnecessary/spurious rewrite
                    if corr_str:
                        spurious_corr_shown += 1
                    elif raw_corr and not corr_str:
                        spurious_corr_hidden += 1

        n = max(1, n_counted)
        prec = 100.0 * tp / max(1, tp + fp)
        rec_ = 100.0 * tp / max(1, tp + fn)
        f1 = 2 * prec * rec_ / max(1e-9, prec + rec_)
        return {
            "n": n_counted,
            "turn_exact_pct": round(100.0 * exact_turn / n, 1),
            "obj_precision_pct": round(prec, 1),
            "obj_recall_pct": round(rec_, 1),
            "obj_f1_pct": round(f1, 1),
            "cum_progress_exact_pct": round(100.0 * cum_exact_turns / max(1, cum_total_turns), 1),
            "spurious_credit_turns": spurious_credit_turns,
            "spurious_credit_pct": round(100.0 * spurious_credit_turns / n, 1),
            "valid_credit_lost_turns": valid_credit_lost_turns,
            "valid_corr_shown": valid_corr_shown,
            "valid_corr_blocked": valid_corr_blocked,
            "spurious_corr_shown": spurious_corr_shown,
            "spurious_corr_hidden": spurious_corr_hidden,
            "formal_viol_pct": round(100.0 * viol_left / n, 1),
        }

    pol_names = ["Raw", "G_simple", "G_word", "G_verb_lex", "G_verb_ud", "G_ctx_lex", "G_ctx_ud", "Repair"]
    e9t_compare = {p: eval_policy_on_subset(sample_e9t, p) for p in pol_names}

    # By provider / model and by unseen scenario on E9-T
    by_model_e9t = {}
    for m in ALL_MODELS:
        sub_m = [r for r in sample_e9t if r["model"] == m]
        by_model_e9t[m] = {p: eval_policy_on_subset(sub_m, p) for p in ["Raw", "G_word", "G_verb_ud", "G_ctx_ud"]}

    by_scenario_e9t = {}
    for sc in UNSEEN_SCENARIOS:
        sub_s = [r for r in sample_e9t if r["scenario"] == sc]
        by_scenario_e9t[sc] = {p: eval_policy_on_subset(sub_s, p) for p in ["Raw", "G_word", "G_verb_ud", "G_ctx_ud"]}

    by_phenom_e9t = {}
    for ph in sorted({r["phenomenon"] for r in sample_e9t}):
        by_phenom_e9t[ph] = {p: eval_policy_on_subset(sample_e9t, p, keep=lambda r, ph=ph: r["phenomenon"] == ph)
                             for p in ["Raw", "G_word", "G_verb_ud", "G_ctx_ud"]}

    # E9-P: Held-out whole-utterance revision prompt variant (R2-C5)
    sample_e9p = [r for r in recs if r["track"] == "E9P"]
    r5_prompt_variant = {}
    for track_label, sub_tr in [("standard_E9T", sample_e9t), ("whole_utterance_E9P", sample_e9p)]:
        c = Counter()
        by_prov = defaultdict(Counter)
        for r in sub_tr:
            rv = G.raw_view(r["raw"])
            gv, fired = G.guard(r["raw"], r["text"])
            prov = "Gemini" if r["model"].startswith("gemini-") else "Gemma-OpenWeight"
            c["n"] += 1
            by_prov[prov]["n"] += 1
            if rv["correction"]:
                c["with_corr"] += 1
                by_prov[prov]["with_corr"] += 1
                m = G.SHAPE.search(rv["correction"])
                if m:
                    o_w = " ".join(w.lower() for w in G.words(m.group(1)))
                    u_w = " ".join(w.lower() for w in G.words(r["text"]))
                    if o_w == u_w:
                        c["quoted_whole_utt"] += 1
                        by_prov[prov]["quoted_whole_utt"] += 1
                    rho = G.anchored_retention(r["text"], m.group(1), m.group(2))
                    if rho >= 0.60:
                        c["high_overlap_ge060"] += 1
                if "R5" in fired:
                    c["r5_hidden"] += 1
                    by_prov[prov]["r5_hidden"] += 1
                    if r["gt_has_error"]:
                        c["r5_hidden_on_error_turn"] += 1
                        by_prov[prov]["r5_hidden_on_error_turn"] += 1
                    else:
                        c["r5_hidden_on_clean_turn"] += 1
                        by_prov[prov]["r5_hidden_on_clean_turn"] += 1
                else:
                    if not r["gt_has_error"]:
                        c["spurious_rewrite_passed_on_clean"] += 1
                        by_prov[prov]["spurious_rewrite_passed_on_clean"] += 1
        r5_prompt_variant[track_label] = {
            "overall": dict(c),
            "by_provider": {k: dict(v) for k, v in by_prov.items()},
            "policies": {p: eval_policy_on_subset(sub_tr, p) for p in ["Raw", "G_word", "G_ctx_ud"]},
        }

    # E9-S: Spoken multi-turn role-play with task history
    sample_e9s = [r for r in recs if r["track"] == "E9S"]
    e9s_by_model = {}
    from speech_e4 import wer
    for m in GEMINI_MODELS:
        sub_m = [r for r in sample_e9s if r["model"] == m]
        wers = []
        tx_disagree = 0
        for r in sub_m:
            rv = G.raw_view(r["raw"])
            tx = rv["transcription"]
            wers.append(wer(r["text"], tx) if tx else 1.0)
            g_tx = G.guard(r["raw"], None)[0]
            g_ref = G.guard(r["raw"], r["text"])[0]
            if (g_tx["score"], g_tx["quests"], bool(g_tx["correction"])) != (g_ref["score"], g_ref["quests"], bool(g_ref["correction"])):
                tx_disagree += 1
        e9s_by_model[m] = {
            "n": len(sub_m),
            "wer_pct": round(100.0 * float(np.mean(wers)), 1) if wers else 0.0,
            "guard_tx_disagree_pct": round(100.0 * tx_disagree / max(1, len(sub_m)), 1),
            "policies": {p: eval_policy_on_subset(sub_m, p) for p in ["Raw", "G_word", "G_verb_ud", "G_ctx_ud"]},
        }

    # Repair & Validator latency + accuracy summary on E9-T
    rep_lats = [r["ms_repair"] for r in rep_map.values() if r.get("ms_repair")]
    repair_stats = {
        "flagged_turns": len(rep_map),
        "trigger_pct": round(100.0 * len(rep_map) / max(1, len(sample_e9t)), 1),
        "median_ms_flagged": round(float(np.median(rep_lats)), 1) if rep_lats else 0.0,
        "p95_ms_flagged": round(float(np.percentile(rep_lats, 95)), 1) if rep_lats else 0.0,
        "mean_ms_per_turn_all": round(sum(rep_lats) / max(1, len(sample_e9t)), 1),
    }

    validator_stats = {}
    rep0_e9t = [r for r in sample_e9t if r["rep"] == 0]
    for judge, jdict in val_map.items():
        lats = []
        tp_v = fp_v = tn_v = fn_v = 0
        for r in rep0_e9t:
            vr = jdict.get(r["key"])
            if not vr:
                continue
            if vr.get("ms"):
                lats.append(vr["ms"])
            try:
                jo = json.loads(G.strip_fence(vr["judge_raw"].strip()))
                flagged_by_judge = not bool(jo.get("follows_rubric", True))
            except Exception:
                flagged_by_judge = False
            # Ground-truth turn defect: either formal rubric violation OR wrong objective credit vs gt_new_obj OR spurious rewrite on clean turn
            rv = G.raw_view(r["raw"])
            q_raw = set(q for q in rv["quests"] if 1 <= q <= 3)
            has_gt_defect = bool(violations(rv, r["text"])) or (q_raw != set(r["gt_new_obj"])) or (not r["gt_has_error"] and bool(rv["correction"]))
            if has_gt_defect and flagged_by_judge:
                tp_v += 1
            elif has_gt_defect and not flagged_by_judge:
                fn_v += 1
            elif not has_gt_defect and flagged_by_judge:
                fp_v += 1
            else:
                tn_v += 1
        validator_stats[judge] = {
            "n": tp_v + fn_v + fp_v + tn_v,
            "gt_defective": tp_v + fn_v,
            "gt_clean": fp_v + tn_v,
            "recall_on_defective_pct": round(100.0 * tp_v / max(1, tp_v + fn_v), 1),
            "false_alarm_on_clean_pct": round(100.0 * fp_v / max(1, fp_v + tn_v), 1),
            "median_ms": round(float(np.median(lats)), 1) if lats else 0.0,
            "p95_ms": round(float(np.percentile(lats, 95)), 1) if lats else 0.0,
        }

    summary = {
        "n_total_requests": len(recs),
        "n_e9t": len(sample_e9t),
        "n_e9p": len(sample_e9p),
        "n_e9s": len(sample_e9s),
        "local_runtime_us": timings_us,
        "e9t_policy_comparison": e9t_compare,
        "e9t_by_model": by_model_e9t,
        "e9t_by_scenario": by_scenario_e9t,
        "e9t_by_phenomenon": by_phenom_e9t,
        "r5_prompt_variant": r5_prompt_variant,
        "e9s_spoken_multiturn": e9s_by_model,
        "repair_stats": repair_stats,
        "validator_stats": validator_stats,
    }
    json.dump(summary, open(os.path.join(RES, "e9_summary.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("Wrote results/e9_summary.json")
    print("Local runtimes (us):", timings_us)
    for p, st in e9t_compare.items():
        print(f"  {p:11s}: TurnExact={st['turn_exact_pct']}% | ObjF1={st['obj_f1_pct']}% | CumExact={st['cum_progress_exact_pct']}% | SpuriousCred={st['spurious_credit_turns']} | LostCred={st['valid_credit_lost_turns']} | BlockedValidCorr={st['valid_corr_blocked']} | SpuriousCorrShown={st['spurious_corr_shown']}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "analyze":
        analyze()
    else:
        run_all(workers=int(sys.argv[2]) if len(sys.argv) > 2 else 8)
        analyze()
