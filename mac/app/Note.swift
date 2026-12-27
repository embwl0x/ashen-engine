import Foundation

/// Words for the agent that are not sent yet, and what they are about. That is settled when the person points, or on the
/// bench with the first word, and nothing that happens later changes it. There is one for a take. It is gone when it is
/// sent or taken back with Escape, and until then it waits where it was written, also when the app has ended meanwhile.
struct Note: Codable {
    var says = "" { didSet { keep() } }
    var take: Take, home: String                       // home: the Ashen that was watched, whose agent it is for
    var spot: CGPoint, at: Double?
    var frame: String?                                 // the picture, when it was pointed at while it was being drawn
    var shot: String?, thing: String?, title: String?, view: Viewpoint?          // from the bench

    init(_ take: Take, _ spot: CGPoint = CGPoint(x: 0.5, y: 0.5), at: Double? = nil) { self.take = take; self.spot = spot; self.at = at; home = Folder.watched ?? "" }

    var isEmpty: Bool { says.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }

    private static var all: [String: Note] = UserDefaults.standard.data(forKey: "unsent").flatMap { try? PropertyListDecoder().decode([String: Note].self, from: $0) } ?? [:] {
        didSet { UserDefaults.standard.set(all.isEmpty ? nil : try? PropertyListEncoder().encode(all), forKey: "unsent") }
    }
    static func of(_ path: String) -> Note? { all[path] }
    func keep() { if isEmpty { if Note.all[take.path] != nil { Note.all[take.path] = nil } } else { Note.all[take.path] = self } }
    func forget() { Note.all[take.path] = nil }
}
