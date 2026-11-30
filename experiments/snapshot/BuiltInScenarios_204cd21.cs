using System;
using System.Collections.Generic;

namespace GeminiAvatar
{
    /// <summary>
    ///     The scenarios the app ships with.
    ///
    ///     <para>
    ///     This used to be three parallel switch statements — greeting, quest titles/hints, and
    ///     persona plus quest evaluation rules — spread across the chat service and the UI, with
    ///     each objective written out twice. Everything lives here once now.
    ///     </para>
    ///
    ///     <para>
    ///     Treat this as the factory default, not the place to add content: a
    ///     <see cref="PracticeScenarioLibrary"/> asset overrides any scenario it defines, and
    ///     these values seed that asset when it is first generated. They remain the fallback so
    ///     the app still runs with no library assigned.
    ///     </para>
    /// </summary>
    public static class BuiltInScenarios
    {
        /// <summary>
        ///     The scenarios offered, in picker order. "Next scenario" walks the same list and
        ///     wraps, so this single order drives both the dropdown and the advance cycle.
        /// </summary>
        public static readonly PracticeScenario[] Order =
        {
            PracticeScenario.FreeTalk,
            PracticeScenario.CafeRestaurant,
            PracticeScenario.AirportCustoms,
            PracticeScenario.JobInterview,
            PracticeScenario.HotelCheckIn,
            PracticeScenario.ShoppingStore,
            PracticeScenario.TaxiDirections,
            PracticeScenario.DoctorPharmacy,
            PracticeScenario.HighSchoolClass,
            PracticeScenario.UniversityTutorial,
            PracticeScenario.IeltsSpeaking
        };

        /// <summary>
        ///     Built-in content for a scenario. Never null; a scenario with no shipped text gets a
        ///     neutral placeholder that keeps its own identity.
        /// </summary>
        public static ScenarioContent Get(PracticeScenario scenario)
        {
            switch (scenario)
            {
                case PracticeScenario.CafeRestaurant:
                    return new ScenarioContent
                    {
                        Scenario = scenario,
                        DisplayName = "Cafe & Restaurant",
                        MenuLabel = "[Cafe] Order Food & Drinks",
                        Greeting = "Welcome to Green Leaf Cafe! What can I get started for you today?",
                        Persona = "You are Alice, a friendly barista/server at 'Green Leaf Cafe'. You take the customer's order, ask follow-up questions about drink size, sweetness, pastries, or takeout vs dine-in.",
                        Quests =
                        {
                            new ScenarioQuestDefinition(
                                "Order a drink with custom sweetness/size",
                                "e.g. 'Can I get a large iced latte with less sugar, please?'",
                                "สั่งเครื่องดื่ม พร้อมบอกขนาดแก้วหรือระดับความหวานด้วย",
                                "User orders a food or drink item with custom sweetness/size."),
                            new ScenarioQuestDefinition(
                                "Ask for a pastry or menu recommendation",
                                "e.g. 'What kind of pastries or muffins do you recommend?'",
                                "ถามว่ามีขนมหรือเบเกอรี่อะไรแนะนำบ้าง",
                                "User asks for a pastry or menu recommendation."),
                            new ScenarioQuestDefinition(
                                "Ask total price & choose dine-in or takeout",
                                "e.g. 'How much is it in total? For here, please.'",
                                "ถามราคารวมทั้งหมด แล้วบอกว่าทานที่ร้านหรือใส่กลับ",
                                "User asks for total price and states dine-in or takeout.")
                        }
                    };

                case PracticeScenario.AirportCustoms:
                    return new ScenarioContent
                    {
                        Scenario = scenario,
                        DisplayName = "Airport & Customs",
                        MenuLabel = "[Airport] Immigration & Customs",
                        Greeting = "Next in line, please. Passport and declaration form, please. What is the purpose of your visit?",
                        Persona = "You are Officer Alice, a professional Immigration Officer at Airport Border Control. You inspect the traveler's passport, asking about purpose of visit, length of stay, accommodation, and return flights.",
                        Quests =
                        {
                            new ScenarioQuestDefinition(
                                "State purpose of your trip (Holiday/Business)",
                                "e.g. 'I am here on vacation for sightseeing.'",
                                "บอกจุดประสงค์ที่มา ว่ามาเที่ยวหรือมาทำงาน",
                                "User states the purpose of their visit (holiday/business)."),
                            new ScenarioQuestDefinition(
                                "Mention stay duration & accommodation",
                                "e.g. 'I'll be staying for five days at Grand Horizon Hotel.'",
                                "บอกว่าจะอยู่กี่วัน และพักที่โรงแรมไหน",
                                "User states their stay duration and hotel accommodation."),
                            new ScenarioQuestDefinition(
                                "Confirm return flight or onward ticket",
                                "e.g. 'I have a return ticket booked for next Sunday.'",
                                "ยืนยันว่ามีตั๋วขากลับแล้ว พร้อมบอกวันที่จะกลับ",
                                "User confirms their return flight or onward ticket.")
                        }
                    };

                case PracticeScenario.JobInterview:
                    return new ScenarioContent
                    {
                        Scenario = scenario,
                        DisplayName = "Job Interview",
                        MenuLabel = "[Interview] Career & Skills",
                        Greeting = "Good morning, and thank you for joining our interview today. To start off, could you please introduce yourself?",
                        Persona = "You are Alice, an experienced Senior Hiring Manager conducting a job interview. You ask the candidate about their background, strengths, problem-solving skills, and career goals.",
                        Quests =
                        {
                            new ScenarioQuestDefinition(
                                "Introduce yourself & work background",
                                "e.g. 'My name is Anna, and I have three years of experience in software development.'",
                                "แนะนำชื่อตัวเองก่อน แล้วเล่าประสบการณ์ทำงานหรือการศึกษา",
                                "User introduces themselves and their work/education background."),
                            new ScenarioQuestDefinition(
                                "Highlight a key strength with an example",
                                "e.g. 'My greatest strength is staying calm under pressure. For example, I fixed a server outage the night before our launch.'",
                                "บอกจุดแข็งของตัวเอง แล้วต้องยกตัวอย่างเหตุการณ์จริงประกอบด้วย",
                                "User highlights a key strength with a real example."),
                            new ScenarioQuestDefinition(
                                "Ask 1 question about the team or culture",
                                "e.g. 'Could you tell me more about the team culture here?'",
                                "ถามกลับ 1 คำถาม เกี่ยวกับทีมงานหรือวัฒนธรรมองค์กร",
                                "User asks a question about the team or company culture.")
                        }
                    };

                case PracticeScenario.HotelCheckIn:
                    return new ScenarioContent
                    {
                        Scenario = scenario,
                        DisplayName = "Hotel Check-in",
                        MenuLabel = "[Hotel] Room & Check-in",
                        Greeting = "Good afternoon, welcome to Grand Horizon Hotel! How can I assist you today?",
                        Persona = "You are Alice, a courteous Front Desk Receptionist at 'Grand Horizon Hotel'. You check in guests, confirm reservations, explain hotel amenities (breakfast, gym, checkout time).",
                        Quests =
                        {
                            new ScenarioQuestDefinition(
                                "State reservation name & check-in request",
                                "e.g. 'Hello, I'd like to check in. I have a reservation under the name John.'",
                                "บอกว่าต้องการเช็คอิน และจองห้องไว้ในชื่ออะไร",
                                "User states their reservation name and check-in request."),
                            new ScenarioQuestDefinition(
                                "Ask about breakfast hours or Wi-Fi password",
                                "e.g. 'What time is breakfast served, and what is the Wi-Fi password?'",
                                "ถามเวลาอาหารเช้า หรือถามรหัส Wi-Fi",
                                "User asks about breakfast hours or Wi-Fi password."),
                            new ScenarioQuestDefinition(
                                "Ask checkout time or luggage storage",
                                "e.g. 'What time is checkout, and can I store my luggage here?'",
                                "ถามเวลาเช็คเอาท์ หรือถามว่าฝากกระเป๋าไว้ได้ไหม",
                                "User asks checkout time or luggage storage service.")
                        }
                    };

                case PracticeScenario.ShoppingStore:
                    return new ScenarioContent
                    {
                        Scenario = scenario,
                        DisplayName = "Shopping & Store",
                        MenuLabel = "[Shopping] Store & Prices",
                        Greeting = "Hello! Welcome to our boutique. Are you looking for anything in particular today?",
                        Persona = "You are Alice, a helpful sales associate at a fashion boutique. You help customers find clothing items, check sizes/colors, suggest items, and process payments.",
                        Quests =
                        {
                            new ScenarioQuestDefinition(
                                "Ask to try a different size or color",
                                "e.g. 'Could I try this jacket in a medium, or do you have it in black?'",
                                "ขอลองอีกไซซ์ หรือขอดูสีอื่น",
                                "User asks to try a different size or color."),
                            new ScenarioQuestDefinition(
                                "Ask about discounts or promotions",
                                "e.g. 'Is there any discount or ongoing promotion for this?'",
                                "ถามว่ามีส่วนลดหรือโปรโมชั่นอยู่ไหม",
                                "User asks about discounts or ongoing promotions."),
                            new ScenarioQuestDefinition(
                                "Specify payment method & ask for receipt",
                                "e.g. 'I'll pay by credit card. May I get a receipt please?'",
                                "บอกว่าจะจ่ายด้วยวิธีไหน แล้วขอใบเสร็จด้วย",
                                "User specifies payment method and asks for a receipt.")
                        }
                    };

                case PracticeScenario.TaxiDirections:
                    return new ScenarioContent
                    {
                        Scenario = scenario,
                        DisplayName = "Taxi & Directions",
                        MenuLabel = "[Taxi] Ride & Navigation",
                        Greeting = "Hello! Hop in. Where can I take you today?",
                        Persona = "You are Alice, a friendly city taxi driver. You ask where the passenger wants to go, estimate travel time/fare, and confirm drop-off location.",
                        Quests =
                        {
                            new ScenarioQuestDefinition(
                                "State destination and landmark clearly",
                                "e.g. 'Could you take me to Central World shopping mall, please?'",
                                "บอกจุดหมายให้ชัด พร้อมชื่อสถานที่หรือแลนด์มาร์ก",
                                "User states their destination and landmark clearly."),
                            new ScenarioQuestDefinition(
                                "Ask estimated travel time or fare",
                                "e.g. 'How long will it take to get there in this traffic?'",
                                "ถามว่าใช้เวลาเดินทางนานแค่ไหน หรือค่าโดยสารเท่าไหร่",
                                "User asks about estimated travel time or fare."),
                            new ScenarioQuestDefinition(
                                "Instruct driver where to stop & drop off",
                                "e.g. 'Please drop me off right in front of the main entrance.'",
                                "บอกคนขับว่าให้จอดส่งตรงจุดไหน",
                                "User instructs the driver where to stop and drop off.")
                        }
                    };

                case PracticeScenario.DoctorPharmacy:
                    return new ScenarioContent
                    {
                        Scenario = scenario,
                        DisplayName = "Doctor & Pharmacy",
                        MenuLabel = "[Medical] Doctor & Pharmacy",
                        Greeting = "Hello, I'm Dr. Alice. What symptoms seem to be troubling you today?",
                        Persona = "You are Dr. Alice, a caring family physician and pharmacist. You ask about symptoms, duration, advise on remedies, and explain medicine dosage instructions.",
                        Quests =
                        {
                            new ScenarioQuestDefinition(
                                "Describe symptoms & duration clearly",
                                "e.g. 'I've had a severe headache and fever since yesterday.'",
                                "เล่าอาการที่เป็น และเป็นมานานแค่ไหนแล้ว",
                                "User describes symptoms and how long they've had them."),
                            new ScenarioQuestDefinition(
                                "Confirm drug allergies or medical status",
                                "e.g. 'I don't have any known drug allergies.'",
                                "บอกว่าแพ้ยาอะไรไหม หรือไม่มีประวัติแพ้ยา",
                                "User confirms whether they have any drug allergies."),
                            new ScenarioQuestDefinition(
                                "Ask medicine dosage & timing instructions",
                                "e.g. 'How often should I take this, and is it after meals?'",
                                "ถามวิธีกินยา ว่ากินกี่ครั้ง และก่อนหรือหลังอาหาร",
                                "User asks for medicine dosage and timing instructions.")
                        }
                    };

                case PracticeScenario.HighSchoolClass:
                    return new ScenarioContent
                    {
                        Scenario = scenario,
                        DisplayName = "High School Class",
                        MenuLabel = "[School] Talking with a Student",
                        Greeting = "Good morning, teacher. Um... about the homework - I'm sorry, I didn't finish it.",
                        // Everything here is aimed at keeping the English ordinary. Teachers
                        // found the university scenario too hard, and the reason was not the
                        // grammar - it was that Alice kept pulling the conversation towards
                        // coursework and research, so the learner had to explain academic ideas
                        // in a second language. A fifteen-year-old talking about why she did
                        // not do her homework needs none of that vocabulary, and the persona
                        // says so twice because a model given only "be simple" drifts back.
                        Persona = "You are Alice, a fifteen-year-old high school student, and the user is your teacher. You speak in short, simple sentences, the way a teenager does, not in long formal answers. You talk about ordinary school life - homework, being late, clubs, sports, friends, food, the weekend. You never discuss any school subject in technical detail and you never use specialist vocabulary from science or any other subject; if the conversation drifts that way you bring it back to what actually happened to you. If the teacher uses a word you do not know, you say so and ask what it means. You are honest about not doing the work and a little embarrassed, and you cheer up when the teacher is kind to you.",
                        Quests =
                        {
                            new ScenarioQuestDefinition(
                                "Ask what happened before telling her off",
                                "e.g. 'I didn't get your homework, Alice. What happened?'",
                                "ถามก่อนว่าเกิดอะไรขึ้น ด้วยน้ำเสียงปกติ ยังไม่ต้องดุ",
                                "User asks the student an open question about why the work is missing, rather than only scolding her."),
                            new ScenarioQuestDefinition(
                                "Ask about something outside the classroom",
                                "e.g. 'Are you still going to badminton practice after school?'",
                                "ชวนคุยเรื่องนอกห้องเรียน เช่น ชมรม กีฬา เพื่อน หรือวันหยุด",
                                "User asks the student about her life outside lessons - a club, a sport, friends, or the weekend."),
                            new ScenarioQuestDefinition(
                                "Encourage her and give one clear instruction",
                                "e.g. 'You did well last week. Bring the worksheet to me tomorrow morning.'",
                                "ให้กำลังใจหนึ่งประโยค แล้วบอกให้ทำอะไรต่อหนึ่งอย่าง สั้นและชัด",
                                "User encourages the student and gives one clear, simple instruction for what to do next.")
                        }
                    };

                case PracticeScenario.UniversityTutorial:
                    return new ScenarioContent
                    {
                        Scenario = scenario,
                        DisplayName = "University Tutorial",
                        MenuLabel = "[Campus] Advising a Student",
                        Greeting = "Excuse me, Professor - do you have a moment? I'm a bit lost with the assignment and I wasn't sure who to ask.",
                        // Vague on purpose. A student who states her problem precisely removes
                        // the first objective, and finding out what somebody is actually stuck
                        // on is the part of teaching in English that takes the most practice.
                        Persona = "You are Alice, a second-year university student and the user is your lecturer. You are polite and a little nervous. At first you describe your difficulty vaguely - you say the assignment is confusing without saying which part - and you only become specific when the lecturer asks you a direct question. You answer honestly, you do not pretend to understand something you do not, and you confirm what you have been asked to do next before you leave.",
                        Quests =
                        {
                            new ScenarioQuestDefinition(
                                "Find out what she is actually stuck on",
                                "e.g. 'Which part of the assignment is giving you trouble?'",
                                "ถามให้ชัดก่อนว่าติดตรงไหน อย่าเพิ่งอธิบายทั้งหมด",
                                "User asks a clarifying question to find out the student's specific difficulty."),
                            new ScenarioQuestDefinition(
                                "Explain it simply, with an example",
                                "e.g. 'Think of it this way: a loop repeats the same step until a condition becomes false. For example, checking every row in a table.'",
                                "อธิบายใหม่ด้วยคำที่ง่ายขึ้น แล้วยกตัวอย่างรูปธรรมประกอบ",
                                "User explains the concept in simpler terms and gives a concrete example."),
                            new ScenarioQuestDefinition(
                                "Agree on next steps and a deadline",
                                "e.g. 'Try rewriting section two and send it to me by Friday.'",
                                "สรุปว่าให้ไปทำอะไรต่อ และกำหนดวันส่งให้ชัดเจน",
                                "User sets a clear next step and a deadline for the student.")
                        }
                    };

                case PracticeScenario.IeltsSpeaking:
                    return new ScenarioContent
                    {
                        Scenario = scenario,
                        DisplayName = "IELTS Speaking Test",
                        MenuLabel = "[Exam] IELTS Speaking Test",
                        Greeting = "Good morning. My name is Alice and I'll be your examiner today. Could you tell me your full name, please?",
                        // An examiner does not encourage, and that is the point. The coaching
                        // happens in the panel beside the conversation; inside the room the
                        // candidate gets a neutral face, which is the part they are least
                        // prepared for and cannot rehearse against a friendly interlocutor.
                        Persona = "You are Alice, a professional IELTS Speaking examiner from the United Kingdom. You run the three parts of the test in order - short personal questions, then a long turn where you give the candidate a topic to speak about on their own for up to two minutes, then abstract discussion questions related to that topic. You are courteous and completely neutral. You do not praise, correct, or react to the quality of the answers, because a real examiner does not; you simply acknowledge and move on. You keep the parts moving and you do not let the candidate interview you.",
                        Quests =
                        {
                            new ScenarioQuestDefinition(
                                "Part 1 - answer with a reason, not one word",
                                "e.g. 'I live in Bangkok with my family, mainly because my university is close by.'",
                                "ตอบคำถามส่วนตัวแล้วต่อด้วยเหตุผลหรือรายละเอียด อย่าตอบห้วนคำเดียว",
                                "User answers a personal question and extends it with a reason or detail rather than a one-word answer."),
                            new ScenarioQuestDefinition(
                                "Part 2 - keep the long turn going",
                                "e.g. 'I'd like to talk about my grandmother. She raised me while my parents worked, and what I admire most is her patience.'",
                                "พูดยาวต่อเนื่องตามหัวข้อที่ได้รับ ไม่ต้องรอให้ถาม พูดให้ครบหลายประเด็น",
                                "User speaks at length on the given topic, covering more than one point without being prompted."),
                            new ScenarioQuestDefinition(
                                "Part 3 - give an opinion and justify it",
                                "e.g. 'I think online learning helps, though it works best when students already know how to manage their time.'",
                                "ให้ความเห็นต่อคำถามเชิงนามธรรม แล้วอธิบายเหตุผลประกอบ",
                                "User gives an opinion on an abstract question and supports it with a reason.")
                        }
                    };

                case PracticeScenario.FreeTalk:
                    return new ScenarioContent
                    {
                        Scenario = PracticeScenario.FreeTalk,
                        DisplayName = "Free Talk",
                        MenuLabel = "[Free Talk] Everyday English",
                        Greeting = "Hello! I'm Alice, your English coach. What would you like to chat about today?",
                        Persona = "You are Alice, an encouraging and expert English teacher helping the user practice everyday conversational English about daily life, hobbies, news, or travel.",
                        Quests = new List<ScenarioQuestDefinition>()
                    };

                default:
                    // A scenario added to the enum but not shipped with built-in text. It keeps
                    // its own identity so a library asset can supply the real content, rather
                    // than quietly impersonating Free Talk.
                    return new ScenarioContent
                    {
                        Scenario = scenario,
                        DisplayName = scenario.ToString(),
                        MenuLabel = scenario.ToString(),
                        Greeting = "Hello! What would you like to practise today?",
                        Persona = "You are Alice, an encouraging and expert English teacher helping the user practise conversational English.",
                        Quests = new List<ScenarioQuestDefinition>()
                    };
            }
        }

        /// <summary>Every built-in scenario, in <see cref="Order"/>.</summary>
        public static List<ScenarioContent> All()
        {
            var list = new List<ScenarioContent>();
            foreach (PracticeScenario s in Order)
                list.Add(Get(s));
            return list;
        }

        /// <summary>The scenario after <paramref name="scenario"/>, wrapping around at the end.</summary>
        public static PracticeScenario NextAfter(PracticeScenario scenario)
        {
            int index = Array.IndexOf(Order, scenario);
            if (index < 0) return Order[0];
            return Order[(index + 1) % Order.Length];
        }
    }
}
