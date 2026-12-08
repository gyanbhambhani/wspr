import Foundation

public struct PromptSet: Codable, Hashable, Identifiable, Sendable {
    public static let restLabel = "rest"

    public let id: String
    public let title: String
    /// All labels including `rest`. For `sentences`, each label is the reference text.
    public let labels: [String]
    /// Suggested response window in seconds.
    public let responseWindow: Double

    public init(id: String, title: String, labels: [String], responseWindow: Double = 2.0) {
        self.id = id
        self.title = title
        self.labels = labels
        self.responseWindow = responseWindow
    }

    public static let yesno = PromptSet(id: "yesno", title: "Yes / No", labels: ["yes", "no", restLabel])

    public static let nato = PromptSet(id: "nato", title: "NATO alphabet", labels: [
        "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india",
        "juliet", "kilo", "lima", "mike", "november", "oscar", "papa", "quebec", "romeo",
        "sierra", "tango", "uniform", "victor", "whiskey", "xray", "yankee", "zulu", restLabel,
    ])

    public static let commands = PromptSet(id: "commands", title: "Commands", labels: [
        "space", "delete", "enter", "send", "cancel", restLabel,
    ])

    /// 50 short everyday dictation sentences (Milestone 2 ASR evaluation). The label is the
    /// reference transcript. No digits, so WER doesn't depend on number formatting.
    public static let sentences = PromptSet(id: "sentences", title: "Sentences (ASR)", labels: [
        "Can you send me the notes from this morning",
        "I will be about ten minutes late",
        "Let's move the meeting to Thursday afternoon",
        "Please remind me to call my mother tonight",
        "The package should arrive by Friday",
        "What time does the store close today",
        "Thanks for your help with the presentation",
        "I'm working from home tomorrow",
        "Could you review this before lunch",
        "The train was delayed again this morning",
        "Add milk and eggs to the shopping list",
        "I really liked the new restaurant downtown",
        "Do you want to grab coffee later",
        "Our flight leaves early on Sunday",
        "Please forward the invoice to accounting",
        "The printer on the third floor is broken",
        "I'll look into it and get back to you",
        "Happy birthday I hope you have a great day",
        "Turn off the lights in the living room",
        "We need to finish the draft by next week",
        "Sorry I missed your call earlier",
        "The weather looks nice for the weekend",
        "Can we schedule a quick call this afternoon",
        "I left my keys on the kitchen table",
        "Please book a table for four at seven",
        "The new version fixes the login problem",
        "Let me know when you get home",
        "I need to renew my passport soon",
        "Send the slides to everyone on the team",
        "The doctor's appointment is on Monday morning",
        "Water the plants while I'm away",
        "That sounds like a good plan to me",
        "Where did you park the car",
        "I'm almost done with the first chapter",
        "Please write a short summary of the article",
        "The kids have soccer practice after school",
        "Open the window it's warm in here",
        "Did you remember to lock the front door",
        "I will pick up dinner on the way home",
        "The battery on my laptop is almost empty",
        "Let's try the other route to avoid traffic",
        "Please cancel my subscription",
        "The meeting notes are in the shared folder",
        "I can't hear you very well right now",
        "We should invite them over for dinner",
        "Call me when you have a minute",
        "The coffee machine needs more water",
        "Remember to bring an umbrella tomorrow",
        "I'll send the final version tonight",
        "Good night and see you in the morning",
    ], responseWindow: 5.0)

    /// The Harvard sentences in six parts of 120 (about 15 minutes each at 1 rep). Used to
    /// record whispered training/eval data for fine-tuning the speech model. The label is
    /// the reference transcript.
    public static let harvard: [PromptSet] = (0..<6).map { part in
        PromptSet(id: "harvard\(part + 1)", title: "Harvard sentences \(part + 1)/6 (ASR training)",
                  labels: Array(HarvardSentences.all[(part * 120)..<((part + 1) * 120)]),
                  responseWindow: 5.0)
    }

    public static let builtIn: [PromptSet] = [.yesno, .nato, .commands, .sentences] + harvard

    /// Sets whose labels are full reference sentences (ASR evaluation / training).
    public var isSentenceSet: Bool { id == "sentences" || id.hasPrefix("harvard") }

    public static func named(_ id: String) -> PromptSet? { builtIn.first { $0.id == id } }
}

public enum SessionMode: String, Codable, CaseIterable, Sendable {
    case voiced, whisper, mouthed, mixed
}
