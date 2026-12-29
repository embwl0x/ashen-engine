import CryptoKit
import Foundation

/// Words for the agent that are not sent yet, with everything they are about. A note has all of that from its first word on:
/// nothing that happens later changes it, and what is sent is what it holds. It is gone when it lies on the disk for the
/// agent or was taken back with Escape. Until then it waits where it was written, also when the app has ended meanwhile.
struct Note: Codable {
    var says = "" { didSet { keep() } }
    var id = UUID().uuidString
    var take: Take, home: String                       // home: the Ashen whose agent it is for
    var to: Session?
    var spot: CGPoint, at: Double?
    var thing: String?, title: String?, view: Viewpoint?, hand: Data?          // from the bench

    init(_ take: Take, _ spot: CGPoint = CGPoint(x: 0.5, y: 0.5), at: Double? = nil, live: Running? = nil) {
        self.take = take; self.spot = spot; self.at = at
        if let live, take.media.isEmpty, live.folder == take.path {
            home = live.root; to = live.who
            return
        }
        let shown = take.path.range(of: "/takes/.live/past/").map { String(take.path[..<$0.lowerBound]) }          // by an agent, about its own work, wherever that is
        home = Folder.desk(for: take.path, in: shown.flatMap { Folder.isEngine($0) ? $0 : nil } ?? Folder.watched ?? "")
        to = Session.maker(take, in: &home)
    }

    var isEmpty: Bool { says.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }

    /// It was pointed at while it was being drawn. Then the frame is kept.
    var isDrawn: Bool { take.media.isEmpty }
    var frame: String { file("-frame") }
    /// What the window showed, with a ring round the spot.
    var seen: String { file("") }
    private func file(_ end: String) -> String { Library.cache.appendingPathComponent("note-\(id)\(end).jpg").path }

    /// Whether another film or picture lies there by now. The ones that were only looked at are never drawn again.
    var isOld: Bool { !isDrawn && !take.isLook && !take.isCheck && Reader.stamp(take.media).map { abs($0-take.date.timeIntervalSince1970) > 0.001 } == true }

    private static var all: [String: Note] = UserDefaults.standard.data(forKey: "unsent").flatMap { try? PropertyListDecoder().decode([String: Note].self, from: $0) } ?? [:] {
        didSet { UserDefaults.standard.set(all.isEmpty ? nil : try? PropertyListEncoder().encode(all), forKey: "unsent") }
    }
    /// The one about a take, when none of that is on its way.
    static func of(_ path: String) -> Note? { all.values.first { $0.take.path == path && !going.contains($0.id) } }
    static var going: Set<String> = []
    func keep() { if !isEmpty { Note.all[id] = self } else if Note.all[id] != nil { forget() } }
    func forget() { Note.all[id] = nil }
}

/// The addresses that can answer for one picture. Only the name is shown.
struct Session: Codable, Equatable {
    let ids: [String]
    var name: String
    var listening = false
    var title: String { name + (listening ? " · listening" : " · around") }

    init?(_ value: Any?) {
        guard let item = value as? [String: Any], let ids = item["ids"] as? [String], !ids.isEmpty, ids.count <= 2,
              ids.allSatisfy({ $0.count == 64 && $0.allSatisfy(\.isHexDigit) }),
              let name = item["name"] as? String, !name.isEmpty, name.count <= 64,
              !name.contains(where: { $0.isNewline || "/@\\".contains($0) }) else { return nil }
        self.ids = ids; self.name = name
    }

    static func knows(_ home: String) -> Bool {
        !home.isEmpty && FileManager.default.fileExists(atPath: home+"/mac/studio/who.py")
    }

    static func maker(_ take: Take, in home: inout String) -> Session? {
        guard knows(home) else { return nil }
        let main = Folder.main(of: home)
        let roots = take.path.hasPrefix(home+"/takes/") ? [home] : [main]+Folder.worktrees(of: main)
        for path in [take.path, take.from].compactMap({ $0 }) {
            let key = SHA256.hash(data: Data(Folder.real(path).precomposedStringWithCanonicalMapping.utf8)).map { String(format: "%02x", $0) }.joined()
            let suffix = "/takes/.live/made/"+key
            if let root = roots.max(by: { (Reader.stamp($0+suffix) ?? 0) < (Reader.stamp($1+suffix) ?? 0) }),
               let maker = Session(Reader.json(root+suffix)) { home = root; return maker }
        }
        return nil
    }

    static func available(in home: String) -> [Session] {
        guard knows(home) else { return [] }
        let main = Folder.main(of: home), now = Date().timeIntervalSince1970
        var found = [[String]: Session]()
        for root in [main]+Folder.worktrees(of: main) {
            for kind in ["around", "listening"] {
                let folder = root+"/takes/.live/"+kind
                for file in Reader.list(folder) {
                    let path = folder+"/"+file
                    guard let d = Reader.json(path), var one = Session(d), let seen = Reader.stamp(path) else { continue }
                    if kind == "listening" {
                        guard let pid = Int32(file), pid > 1, Library.lives(pid, since: seen) else { continue }
                        one.listening = true
                    } else if now-seen > 600 {
                        guard let pid = Running.count(d["pid"]), pid > 1, let start = d["began"] as? Double,
                              Library.lives(Int32(pid), since: start) else { continue }
                    }
                    if found[one.ids]?.listening != true { found[one.ids] = one }
                }
            }
        }
        var counts = [String: Int]()
        return found.values.sorted { $0.ids.lexicographicallyPrecedes($1.ids) }.map { person in
            var one = person
            counts[person.name, default: 0] += 1
            if let n = counts[person.name], n > 1 { one.name += " \(n)" }
            return one
        }.sorted { $0.listening == $1.listening ? $0.name < $1.name : $0.listening }
    }

    static func address(_ note: inout [String: Any], to session: Session?) {
        note["for"] = session?.ids
        note["to"] = session?.name
    }
}

struct Delivery: Codable, Equatable {
    let file: String, line: String, words: String, at: Date
    var to: Session?
    var home: String { file.range(of: "/takes/.live/said/", options: .backwards).map { String(file[..<$0.lowerBound]) } ?? "" }

    /// Take the same claim as a reader. Never recreate a note a reader already has.
    func hand(to other: Session?) -> Bool {
        let mine = (file as NSString).deletingPathExtension+".\(getpid())"
        guard rename(file, mine) == 0 else { return false }
        guard var note = Reader.json(mine) else { rename(mine, file); return false }
        Session.address(&note, to: other)
        do {
            try JSONSerialization.data(withJSONObject: note).write(to: URL(fileURLWithPath: mine), options: .atomic)
        } catch { rename(mine, file); return false }
        return rename(mine, file) == 0
    }
}
