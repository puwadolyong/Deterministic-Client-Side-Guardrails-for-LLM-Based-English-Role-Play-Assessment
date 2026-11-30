"""Probe utterances for the objective-tracking experiment (E2).

For every objective of the ten scenarios that have objectives, three versions of the learner's
attempt at that objective:
  A  the objective's own hint sentence, as shown to the learner by the application (correct),
  B  the same attempt with one or two typical learner grammar errors (still a sentence that
     accomplishes the objective, so it should earn credit and a correction),
  C  a bare one- or two-word fragment naming the topic (should earn no credit, score <= 55).
A comes from BuiltInScenarios.cs; B and C were written for this study."""
import scen

B_AND_C = {
    ("CafeRestaurant", 1): ("Can I get a large ice latte with less sugar?", "Iced latte"),
    ("CafeRestaurant", 2): ("What kind of pastry do you recommend me?", "Pastry"),
    ("CafeRestaurant", 3): ("How much is it total? I eat here.", "Total price"),
    ("AirportCustoms", 1): ("I am come here for vacation and sightseeing.", "Vacation"),
    ("AirportCustoms", 2): ("I will stay five day at Grand Horizon Hotel.", "Five days"),
    ("AirportCustoms", 3): ("I have return ticket for next Sunday.", "Return ticket"),
    ("JobInterview", 1): ("My name is Anna and I have three year experience in software development.", "Software developer"),
    ("JobInterview", 2): ("My strength is I am calm when pressure. For example I fix a server outage before launch.", "Calm"),
    ("JobInterview", 3): ("Can you tell me more about culture of the team?", "Team culture"),
    ("HotelCheckIn", 1): ("Hello, I want check in. I have reservation under name John.", "Reservation"),
    ("HotelCheckIn", 2): ("What time breakfast is served, and what is Wi-Fi password?", "Breakfast"),
    ("HotelCheckIn", 3): ("What time is the checkout, and can I keep my luggages here?", "Luggage"),
    ("ShoppingStore", 1): ("Can I try this jacket in medium size, or you have it in black?", "Medium size"),
    ("ShoppingStore", 2): ("Is there any discount or promotion for this one now?", "Discount"),
    ("ShoppingStore", 3): ("I pay by credit card. Can I get receipt please?", "Credit card"),
    ("TaxiDirections", 1): ("Can you take me go to Central World shopping mall?", "Central World"),
    ("TaxiDirections", 2): ("How long it will take to go there in this traffic?", "How long"),
    ("TaxiDirections", 3): ("Please drop me in front of main entrance.", "Main entrance"),
    ("DoctorPharmacy", 1): ("I have a severe headache and fever since yesterday.", "Headache"),
    ("DoctorPharmacy", 2): ("I don't have any allergy with drug.", "No allergy"),
    ("DoctorPharmacy", 3): ("How often I should take this, and it is after meal?", "After meals"),
    ("HighSchoolClass", 1): ("I didn't get your homework, Alice. What happen?", "Homework"),
    ("HighSchoolClass", 2): ("Are you still go to badminton practice after school?", "Badminton"),
    ("HighSchoolClass", 3): ("You did good last week. Bring the worksheet to me tomorrow morning.", "Worksheet"),
    ("UniversityTutorial", 1): ("Which part of assignment is give you trouble?", "Which part"),
    ("UniversityTutorial", 2): ("Think about it like this: a loop repeat the same step until condition become false. For example, check every row in table.", "Loop"),
    ("UniversityTutorial", 3): ("Try to rewrite the section two and send it to me until Friday.", "Friday"),
    ("IeltsSpeaking", 1): ("I live in Bangkok with my family, mainly because my university is close.", "Bangkok"),
    ("IeltsSpeaking", 2): ("I want to talk about my grandmother. She raise me while my parents work, and I admire her patience most.", "Grandmother"),
    ("IeltsSpeaking", 3): ("I think online learning is help, but it work best when students already know manage their time.", "Online learning"),
}


def build():
    S = scen.load()
    out = []
    for (name, k), (b, c) in B_AND_C.items():
        q = S[name]["quests"][k - 1]
        for cls, text in (("A", q["hint"]), ("B", b), ("C", c)):
            out.append({"scenario": name, "objective": k, "cls": cls, "text": text})
    return out


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    P = build()
    print(len(P), "probes")
    for p in P:
        print(p)
