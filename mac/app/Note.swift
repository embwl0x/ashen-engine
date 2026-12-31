import CryptoKit
import Foundation

/// Identify the picture when it goes on stage. The same name can belong to somebody else by the first word.
struct Picture: Codable {
    let path: String, stamp: [Int64]?

    init(_ file: String) {
        path = Folder.real(file)
        stamp = Reader.movieStamp(path).map { Array($0.prefix(3)) }
    }

    /// Who drew it, or only showed it, as these checkouts know. The latest first.
    func known(_ roots: [String]) -> [(root: String, who: [Session], shown: Bool, date: Double)] {
        guard let stamp else { return [] }
        let suffix = "/takes/.live/made/"+SHA256.hash(data: Data(path.precomposedStringWithCanonicalMapping.utf8)).map { String(format: "%02x", $0) }.joined()
        return roots.compactMap { root in
            guard let record = Reader.json(root+suffix), record["stamp"] as? [Int64] == stamp else { return nil }
            let found = Session.read(record["who"], root)
            return found.isEmpty ? nil : (root, found, record["shown"] as? Bool == true, Reader.stamp(root+suffix) ?? 0)
        }.sorted { $0.date > $1.date }
    }
    func makers(_ roots: [String]) -> [Session] { known(roots).filter { !$0.shown }.flatMap(\.who) }

    static func of(_ take: Take) -> [Picture] {
        [take.media, take.from == nil ? nil : take.movie].compactMap { $0.map(Picture.init) }
    }
}

/// Words for the agent that are not sent yet, with everything they are about. A note has all of that from its first word on:
/// nothing that happens later changes it, and what is sent is what it holds. It is gone when it lies on the disk for the
/// agent or was taken back with Escape. Until then it waits where it was written, also when the app has ended meanwhile.
struct Note: Codable {
    var says = "" { didSet { keep() } }
    var id = UUID().uuidString
    var take: Take, home: String                       // home: the Ashen whose agent it is for
    var makers: [Session]?                              // who drew it. nil keeps looking
    var guessed: Bool?                                  // nobody has said so yet, so it keeps looking too
    var shown: Bool?                                    // it is from who only showed it, until it turns out who drew it
    var pictures: [Picture]?
    var talk: String?                                   // the film it belongs to while somebody directs
    var spot: CGPoint, at: Double?
    var thing: String?, title: String?, view: Viewpoint?, hand: Data?          // from the bench

    init(_ take: Take, _ spot: CGPoint = CGPoint(x: 0.5, y: 0.5), at: Double? = nil, on pane: Pane) {
        self.take = take; self.spot = spot; self.at = at
        home = Folder.watched ?? ""
        if let live = pane.live?.run, take.media.isEmpty, live.folder == take.path { home = live.root; makers = live.who }
        else if pane.take?.media == take.media { pictures = pane.pictures }
    }

    /// Who drew it can still turn out.
    var isOpen: Bool { makers == nil || guessed == true || shown == true }

    mutating func locate(_ mail: Mail) {
        guard isOpen else { return }
        let supports = mail.supports
        if !home.isEmpty { home = Folder.desk(for: take.path, in: home) }
        // Who drew the picture, or the one it was made from, comes before whoever only showed it. The latest of each.
        let known = (pictures ?? []).flatMap { $0.known(Array(supports)) }
        if let one = known.first(where: { !$0.shown }) ?? known.first {
            home = one.root; makers = one.who; guessed = nil; shown = one.shown ? true : nil
            return
        }
        // Somebody put this together outside of Ashen, so no drawing says whose it is. It is by whoever works beside it.
        guard makers == nil, !isDrawn, !home.isEmpty, let one = mail.neighbour(of: Folder.real(take.media), not: Folder.main(of: home)) else { return }
        home = one.root; makers = [one]; guessed = true
    }

    var isEmpty: Bool { says.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }

    /// It was pointed at while it was being drawn. Then the frame is kept.
    var isDrawn: Bool { take.media.isEmpty }
    var frame: String { file("-frame") }
    /// What the window showed, with a ring round the spot.
    var seen: String { file("") }
    private func file(_ end: String) -> String { Library.cache.appendingPathComponent("note-\(id)\(end).jpg").path }

    /// Whether another film or picture lies there by now. The ones that were only looked at are never drawn again.
    var isOld: Bool {
        guard !isDrawn && !take.isLook && !take.isCheck else { return false }
        if let stamp = pictures?.first?.stamp { return Picture(take.media).stamp != stamp }
        return Reader.stamp(take.media).map { abs($0-take.date.timeIntervalSince1970) > 0.001 } == true
    }

    private static var all: [String: Note] = UserDefaults.standard.data(forKey: "unsent").flatMap { try? PropertyListDecoder().decode([String: Note].self, from: $0) } ?? [:] {
        didSet { UserDefaults.standard.set(all.isEmpty ? nil : try? PropertyListEncoder().encode(all), forKey: "unsent") }
    }
    /// The rename consumes the temporary file, even when the reader takes the note before we return.
    private var posting: String { "posting."+id }
    func publish(_ new: String, as file: String) -> Bool {
        let defaults = UserDefaults.standard
        defaults.set(new, forKey: posting)
        if defaults.synchronize(), renamex_np(new, file, UInt32(RENAME_EXCL)) == 0 { return true }
        defaults.removeObject(forKey: posting)
        defaults.synchronize()
        return false
    }

    /// Who gets the notes about what somebody drew, when the person picked another than who drew it. [] is whoever is free.
    /// It stays until the person picks again, and says nothing about what others drew. Where nobody knows who that was, it holds for the folder.
    private static var picks: [String: [Session]] = UserDefaults.standard.data(forKey: "picks").flatMap { try? PropertyListDecoder().decode([String: [Session]].self, from: $0) } ?? [:] {
        didSet { UserDefaults.standard.set(try? PropertyListEncoder().encode(picks), forKey: "picks") }
    }
    private var drawer: String {
        if let makers, !makers.isEmpty, guessed != true { return makers.map(\.id).sorted().joined(separator: " ") }
        return isDrawn ? take.path : (take.media as NSString).deletingLastPathComponent
    }
    /// What was picked for this very note stays with it, whatever turns out about who drew the picture.
    var chosen: [Session]?
    /// Whom this one note waits for. The next ones go where they went before.
    var waits: [Session]?
    var pick: [Session]? { get { chosen ?? Note.picks[drawer] } set { chosen = newValue; Note.picks[drawer] = newValue } }

    /// Who was picked before anybody knew who drew it.
    func settle() { if let chosen { Note.picks[drawer] = chosen } }

    static func of(_ path: String) -> Note? {
        for note in all.values where note.take.path == path && !going.contains(note.id) {
            if let new = UserDefaults.standard.string(forKey: note.posting) {
                if Reader.stamp(new) == nil && errno == ENOENT { note.forget(); continue }
                UserDefaults.standard.removeObject(forKey: note.posting)
                if UserDefaults.standard.synchronize() { unlink(new) }
            }
            return note
        }
        return nil
    }
    static var going: Set<String> = []
    func keep() { if !isEmpty { Note.all[id] = self } else if Note.all[id] != nil { forget() } }
    func forget() { Note.all[id] = nil; UserDefaults.standard.removeObject(forKey: posting) }
}

struct Session: Codable, Equatable {
    let id: String
    var name: String, root: String
    var last = 0.0, named = 0.0, seen = 0.0
    var here = false, listening = false, outer = false
    /// It drew nothing for a while but may well be at work. Most of what an agent does is not drawing.
    var recent: Bool { here || Date().timeIntervalSince1970-seen < 12*3600 }
    var state: String {
        if listening { return " · listening" }
        let quiet = Int(Date().timeIntervalSince1970-seen)/60
        return here ? "" : quiet < 60 ? " · quiet for \(quiet) min" : " · quiet for \(quiet/60) h"
    }

    mutating func include(_ other: Session) {
        last = max(last, other.last)
        if other.named > named || other.named == named && other.seen > seen { name = other.name; named = other.named }
        if here == other.here ? other.seen > seen : other.here { root = other.root; seen = other.seen }
        here = here || other.here
        listening = listening || other.listening
    }

    static func read(_ value: Any?, _ root: String) -> [Session] {
        (value as? [[String: Any]] ?? []).compactMap { d in
            guard let id = d["id"] as? String, id.utf8.count == 64, id.allSatisfy(\.isHexDigit),
                  let name = (d["word"] ?? d["alias"] ?? d["name"]) as? String else { return nil }
            let n = d["number"] as? Int ?? 1
            return Session(id: id, name: String(name.prefix(64))+(n > 1 ? " \(n)" : ""), root: root,
                           last: d["last"] as? Double ?? 0, named: d["named"] as? Double ?? 0, outer: d["outer"] as? Bool ?? false)
        }
    }
}

struct Delivery: Equatable {
    let file: String, root: String, saved: String?, words: String, to: Session?
    var away: Bool { to?.here == false }
    var directs: Bool { Reader.json(file)?["direct"] != nil }

    var line: String {
        if let saved { return saved }
        guard let d = Reader.json(file), let path = d["file"] as? String,
              let spot = d["spot"] as? [Double], spot.count == 2, spot.allSatisfy({ (0...1).contains($0) }) else { return words }
        guard var take = Reader.alone(path) else { return "About \(path): \(words)" }
        if let drawing = d["drawing"] as? String { take.path = drawing }
        return Words.note(words, take, CGPoint(x: spot[0], y: spot[1]), at: d["at"] as? Double,
                          drawn: d["drawing"] != nil, old: d["changed"] != nil, thing: d["thing"] as? String)
    }

    static func folder(_ root: String, _ to: Session?, direct: Bool = false) -> String {
        (to?.root ?? root)+"/takes/.live/"+(to.map { "for/"+$0.id } ?? (direct ? "direct" : "said"))
    }

    func hand(to other: Session?) -> Bool {
        let folder = Delivery.folder(root, other, direct: directs)
        try? Reader.files.createDirectory(atPath: folder, withIntermediateDirectories: true)
        let target = folder+"/"+(file as NSString).lastPathComponent
        let base = root+"/takes/.live/", stem = (file as NSString).deletingPathExtension
        guard stem.hasPrefix(base+"said/") else { return renamex_np(file, target, UInt32(RENAME_EXCL)) == 0 }

        // Older readers tidy said. Claim the words, link their pictures first, then replace the words whole.
        let mine = stem+".\(getpid())"
        guard renamex_np(file, mine, UInt32(RENAME_EXCL)) == 0 else { return false }
        defer { renamex_np(mine, file, UInt32(RENAME_EXCL)) }
        guard var note = Reader.json(mine) else { return false }
        var changed = false
        for (key, end) in [("seen", ".jpg"), ("file", "-frame.jpg")] {
            let old = stem+end
            guard note[key] as? String == old, let stamp = Reader.movieStamp(old) else { continue }
            let pictures = base+"pictures", new = pictures+"/"+(old as NSString).lastPathComponent
            try? Reader.files.createDirectory(atPath: pictures, withIntermediateDirectories: true)
            guard link(old, new) == 0 || Reader.movieStamp(new) == stamp else { return false }
            note[key] = new
            changed = true
        }
        if changed {
            guard let data = try? JSONSerialization.data(withJSONObject: note, options: [.withoutEscapingSlashes]),
                  (try? data.write(to: URL(fileURLWithPath: mine), options: .atomic)) != nil else { return false }
        }
        return renamex_np(mine, target, UInt32(RENAME_EXCL)) == 0
    }
}

/// Read the mail and its possible readers together, including those in other checkouts.
struct Mail {
    var pending = Set<String>()
    var sessions = [String: Session](), waiting = [Delivery](), supports = Set<String>()
    /// Those who are here, then those who were here today, the latest first.
    var people: [Session] {
        sessions.values.filter(\.here).sorted { $0.name < $1.name } + sessions.values.filter { !$0.here && $0.recent }.sorted { $0.seen > $1.seen }.prefix(6)
    }

    /// Who worked last in the worktree a file is in. Outside of any, in the one that lies closest: beside it, or in a folder beside it.
    func neighbour(of path: String, not main: String) -> Session? {
        let inside = Folder.worktrees(of: main).map(Folder.real).first { path.hasPrefix($0+"/") }
        let file = path.split(separator: "/").dropLast()
        func near(_ one: Session) -> Int {
            let root = one.root.split(separator: "/"), shared = zip(file, root).prefix { $0 == $1 }.count
            return one.root != main && inside ?? one.root == one.root && root.count-shared <= 2 && !(main+"/").hasPrefix("/"+root.prefix(shared).joined(separator: "/")+"/") ? shared : 0
        }
        let all = sessions.values.filter(\.recent).map { ($0, near($0)) }.filter { $0.1 > 0 }
        return all.max { ($0.1, $0.0.seen) < ($1.1, $1.0.seen) }?.0
    }

    /// Whom the person picked for this note or its picture, else who has the film it belongs to, else who drew it.
    func recipient(_ note: Note, in talk: Talk?) -> Session? {
        if let chosen = note.waits ?? note.pick { return one(of: chosen) }
        if let id = note.talk {
            if let talk, talk.id == id { if let to = director(talk) { return to } }
            else if let to = Talk.saved("picked."+id) { return one(of: [to]) }
        }
        return one(of: note.makers ?? [])
    }

    func one(of makers: [Session]) -> Session? {
        let all = makers.map { maker -> Session in
            if var one = sessions[maker.id] {
                if !one.here { one.root = maker.root }
                return one
            }
            var away = maker
            away.here = false; away.listening = false
            return away
        }
        if let present = all.first(where: \.listening) ?? all.first(where: \.here) { return present }
        return makers.first?.outer == true ? all.first : all.max { $0.last < $1.last }
    }

    init(_ roots: [String] = []) {
        for root in roots {
            let base = root+"/takes/.live/"
            guard (try? String(contentsOfFile: root+"/mac/studio/listen.py", encoding: .utf8))?.contains("takes/.live/for/") == true else { continue }
            supports.insert(root)
            for kind in ["around/", "listening/", ""] {
                for file in Reader.list(base+kind) where !kind.isEmpty || file.hasSuffix(".json") {
                    let path = base+kind+file
                    guard var d = Reader.json(path), let stamp = Reader.stamp(path) else { continue }
                    let around = kind == "around/", listening = kind == "listening/"
                    if around, let names = Reader.json(base+"names/"+file) { d.merge(names) { _, new in new } }
                    let pid = listening ? Int32(file) : d["pid"] as? Int32
                    let alive = pid.map { $0 > 1 && Library.lives($0, since: d["began"] as? Double ?? stamp, exact: around) }
                    if !around && alive != true { continue }
                    if kind.isEmpty && d["reads"] as? Bool != true { continue }
                    for var one in Session.read(around ? [d] : d["who"], root) {
                        one.here = alive ?? (Date().timeIntervalSince1970-stamp < 630)
                        one.listening = listening; one.seen = stamp
                        if let old = sessions[one.id] { one.include(old) }
                        sessions[one.id] = one
                    }
                }
            }
        }
        for root in roots {
            let base = root+"/takes/.live/"
            for box in ["said", "direct"]+Reader.list(base+"for").map({ "for/"+$0 }) {
                let folder = base+box+"/"
                for name in Reader.list(folder) {
                    let ext = (name as NSString).pathExtension
                    var file = folder+name
                    guard ext == "json" || Int32(ext) != nil else { continue }
                    pending.insert((name as NSString).deletingPathExtension)
                    if let pid = Int32(ext), pid > 1 {
                        guard kill(pid, 0) != 0 && errno == ESRCH else { continue }
                        let back = (file as NSString).deletingPathExtension+".json"
                        if renamex_np(file, back, UInt32(RENAME_EXCL)) == 0 { file = back }
                    }
                    guard let d = Reader.json(file), let words = d["says"] as? String else { continue }
                    let id = String(box.dropFirst(4))
                    let to = !box.hasPrefix("for/") ? nil : sessions[id] ?? Session(id: id, name: d["recipient"] as? String ?? "the maker", root: root)
                    waiting.append(Delivery(file: file, root: root, saved: d["line"] as? String, words: words, to: to))
                }
            }
        }
        waiting.sort { $0.file < $1.file }
        // Pictures stay put when the note moves, even between checkouts.
        let week = Date().timeIntervalSince1970-7*86400
        for root in supports {
            let folder = root+"/takes/.live/pictures/"
            for file in Reader.list(folder) where file.hasSuffix(".jpg") {
                let stem = String(file.dropLast(file.hasSuffix("-frame.jpg") ? 10 : 4))
                let parts = stem.split(separator: ".", maxSplits: 1, omittingEmptySubsequences: false)
                guard let ms = Int64(parts[0]), Double(ms)/1000 < week,
                      parts.count == 1 || UUID(uuidString: String(parts[1])) != nil, !pending.contains(stem) else { continue }
                unlink(folder+file)
            }
        }
    }
}
