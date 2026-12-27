import SwiftUI

/// Something in the scene that can be picked, and what is inside it.
struct Thing: Identifiable, Equatable {
    var name: String, title: String, count: Int, inside: [Thing], box: CGRect?
    var id: String { name }

    init?(_ said: [String: Any]) {
        guard let name = said["name"] as? String else { return nil }
        self.name = name
        title = said["title"] as? String ?? Reader.plain(name)
        count = said["count"] as? Int ?? 1
        inside = (said["inside"] as? [[String: Any]] ?? []).compactMap(Thing.init)
        box = Thing.box(said["box"])
    }

    /// Left, top, right and bottom, from 0 to 1.
    static func box(_ said: Any?) -> CGRect? {
        guard let b = said as? [Double], b.count == 4 else { return nil }
        return CGRect(x: b[0], y: b[1], width: b[2]-b[0], height: b[3]-b[1])
    }
    func find(_ name: String) -> [Thing]? {                                      // from here down to it
        if name == self.name { return [self] }
        for one in inside { if let way = one.find(name) { return [self]+way } }
        return nil
    }
    func like(_ words: String) -> [Thing] { (title.localizedCaseInsensitiveContains(words) || name.localizedCaseInsensitiveContains(words) ? [self] : [])+inside.flatMap { $0.like(words) } }
}

/// What a control holds, in the form the engine gave it.
enum Value: Equatable {
    case number(Double), words(String), yes(Bool), many([Double]), none

    init(_ said: Any?) {
        switch said {
        case let n as NSNumber where CFGetTypeID(n) == CFBooleanGetTypeID(): self = .yes(n.boolValue)
        case let n as NSNumber: self = .number(n.doubleValue)
        case let s as String: self = .words(s)
        case let a as [Double]: self = .many(a)
        default: self = .none
        }
    }
    var said: Any {
        switch self {
        case .number(let n): n == n.rounded() && abs(n) < 1e9 ? Int(n) : n
        case .words(let s): s
        case .yes(let b): b
        case .many(let a): a
        case .none: NSNull()
        }
    }
    var number: Double? { if case .number(let n) = self { n } else { nil } }
    var many: [Double]? { if case .many(let a) = self { a } else { nil } }
    var text: String {
        switch self {
        case .number(let n): n.formatted(.number.precision(.fractionLength(0...3)).grouping(.never))
        case .words(let s): s
        case .yes(let b): b ? "On" : "Off"
        case .many(let a): a.map { Value.number($0).text }.joined(separator: ", ")
        case .none: ""
        }
    }

    var colour: NSColor? {
        if case .words(let s) = self, s.hasPrefix("#"), let n = Int(s.dropFirst().prefix(6), radix: 16), s.count >= 7 {
            return NSColor(srgbRed: Double(n >> 16)/255, green: Double(n >> 8 & 255)/255, blue: Double(n & 255)/255, alpha: 1)
        }
        return many.flatMap { $0.count >= 3 ? NSColor(srgbRed: $0[0], green: $0[1], blue: $0[2], alpha: 1) : nil }
    }
    func with(_ colour: NSColor) -> Value {
        guard let c = colour.usingColorSpace(.sRGB) else { return self }
        let rgb = [c.redComponent, c.greenComponent, c.blueComponent].map { min(1, max(0, Double($0))) }
        if let many { return .many(rgb.map { ($0*1e4).rounded()/1e4 }+many.dropFirst(3)) }
        return .words("#"+rgb.map { String(format: "%02x", Int(($0*255).rounded())) }.joined())
    }
}

/// One thing about a thing that a hand can change.
struct Field: Identifiable, Equatable {
    enum Kind: String { case number, color, choice, `switch`, text, place }
    var path: String, title: String, about: String, kind: Kind, value: Value
    var range: ClosedRange<Double>, step: Double?, choices: [Value], unit: String
    var id: String { path }

    init?(_ said: [String: Any]) {
        guard let path = said["path"] as? String, let kind = (said["type"] as? String).flatMap(Kind.init) else { return nil }
        self.path = path; self.kind = kind
        title = said["title"] as? String ?? Reader.plain(path)
        about = said["about"] as? String ?? ""
        value = Value(said["value"])
        let now = value.number ?? 0, low = said["low"] as? Double ?? min(0, 2*now), high = said["high"] as? Double ?? (now > 0 ? 2*now : low+1)
        range = low...max(low+1e-6, high)
        step = (said["step"] as? Double).flatMap { $0 > 0 ? $0 : nil }
        choices = (said["choices"] as? [Any] ?? []).map(Value.init)
        unit = said["unit"] as? String ?? ""
    }
}

/// Where somebody stands who looks around in a scene. The film keeps its own camera.
struct Viewpoint: Equatable {
    var eye: SIMD3<Double>, target: SIMD3<Double>, fov: Double

    init?(_ said: Any?) {
        guard let d = said as? [String: Any], let e = d["eye"] as? [Double], let t = d["target"] as? [Double], e.count == 3, t.count == 3 else { return nil }
        eye = SIMD3(e[0], e[1], e[2]); target = SIMD3(t[0], t[1], t[2]); fov = d["fov"] as? Double ?? 40
    }
    var said: [String: Any] { ["eye": [eye.x, eye.y, eye.z], "target": [target.x, target.y, target.z], "fov": fov] }

    /// Round what the camera looks at, in degrees. Up is z.
    mutating func turn(_ across: Double, _ up: Double) {
        let d = eye-target, r = max(1e-6, (d*d).sum().squareRoot())
        let a = atan2(d.y, d.x)-across * .pi/180, h = min(1.5, max(-1.5, asin(min(1, max(-1, d.z/r)))+up * .pi/180))
        eye = target+r*SIMD3(cos(h)*cos(a), cos(h)*sin(a), sin(h))
    }
    mutating func closer(_ by: Double) { eye = target+(eye-target)/by }
}

/// A scene somebody has open to change things in it. It holds what the hand changed and has the engine draw it. The take
/// itself is never touched.
final class Bench: ObservableObject {
    struct Picked: Equatable { var name: String, title: String, box: CGRect?, line: [CGPoint], only: String?, spot: CGPoint? }
    typealias Hand = [String: Any]

    @Published private(set) var things: [Thing] = []
    @Published private(set) var picked: Picked?
    @Published private(set) var fields: [Field] = []
    @Published private(set) var opening = true
    @Published private(set) var reading = false
    @Published private(set) var keeping = false
    @Published private(set) var slow = false               // whoever waits is told that something happens
    @Published var trouble: String?                        // why nothing can be changed
    @Published private(set) var problem: String?           // what the last change ran into
    @Published private(set) var hand: Hand = [:]
    @Published private(set) var view: Viewpoint?           // nil while it is the film's own camera
    @Published var alone = false { didSet { if alone != oldValue { read() } } }          // only this copy, or all like it
    @Published var open: Set<String> = []
    @Published var more = false
    @Published var words = ""
    @Published var note = ""

    let take: Take
    private(set) var at: Double
    var show: (CGImage?, Bool) -> Void = { _, _ in }, traced: (Picked?) -> Void = { _ in }, size: (Bool) -> CGSize = { _ in .zero }
    var again: () -> Void = {}, send: () -> Void = {}
    private let engine: Closer, undo: UndoManager?
    private(set) var made: String?                         // the newest take that was kept here
    private var own: Viewpoint?, kept: Hand?, over = false
    private var burst = false, rest: DispatchWorkItem?     // a slider that moves is one step to undo

    init(_ take: Take, at: Double, engine: Closer, undo: UndoManager?) {
        self.take = take; self.at = at; self.engine = engine; self.undo = undo
        hand = Bench.kept(take)
    }

    // What was changed and not kept waits for the next time.

    private static func kept(_ take: Take) -> Hand {
        ((UserDefaults.standard.dictionary(forKey: "hands")?[take.path] as? Data).flatMap { try? JSONSerialization.jsonObject(with: $0) }) as? Hand ?? [:]
    }
    private func save() {
        var all = UserDefaults.standard.dictionary(forKey: "hands") ?? [:]
        all[take.path] = canKeep ? try? JSONSerialization.data(withJSONObject: hand) : nil
        UserDefaults.standard.set(all, forKey: "hands")
    }
    var canUndo: Bool { undo?.canUndo == true }
    var canRedo: Bool { undo?.canRedo == true }
    var canKeep: Bool { !hand.isEmpty && !(hand as NSDictionary).isEqual(kept ?? [:]) }

    func close() {
        over = true
        rest?.cancel(); settle?.cancel()
        undo?.removeAllActions(withTarget: self)
        save()
    }

    // Asking.

    private func ask(_ what: [String: Any], _ done: @escaping ([String: Any], CGImage?) -> Void) {
        var what = what
        what["at"] = at; what["hand"] = hand
        if let view, what["do"] as? String != "keep" { what["view"] = view.said }
        engine.ask(what, about: take) { [weak self] answer, image in
            guard let self, !self.over else { return }
            done(answer, image)
        }
    }
    private static func why(_ answer: [String: Any]) -> String { answer["no"] as? String ?? "The engine did not answer." }

    /// What there is, and where it is in the picture.
    func look() {
        ask(["do": "things"]) { [weak self] answer, _ in
            guard let self else { return }
            let first = self.opening
            self.opening = false
            guard let said = answer["things"] as? [[String: Any]] else { if first { self.trouble = Bench.why(answer) }; return }
            self.trouble = answer["changes"] as? Bool == false ? answer["why"] as? String ?? "Nothing in this scene can be changed by hand." : nil
            let things = said.compactMap(Thing.init)
            if things != self.things { self.things = things }
            if let own = Viewpoint(answer["view"]) { self.own = own }
            if first, !self.hand.isEmpty || self.view != nil { self.draw() }
            // What is picked may have moved.
            if var p = self.picked, let box = self.way(to: p.name)?.last.map(\.box) {
                if let a = p.box, let b = box, abs(a.minX-b.minX)+abs(a.minY-b.minY)+abs(a.maxX-b.maxX)+abs(a.maxY-b.maxY) < 0.02 {} else { p.line = []; p.box = box }
                self.picked = p
            }
            self.traced(self.picked)
        }
    }

    /// What the panel is about: the one that was clicked, or all that are like it.
    var heading: String { picked.map { p in alone || p.only == nil ? p.title : way(to: p.name)?.last?.title ?? p.title } ?? "" }

    private func way(to name: String) -> [Thing]? {
        for one in things { if let way = one.find(name) { return way } }
        return nil
    }

    /// Whatever is under the pointer.
    func pick(_ spot: CGPoint) {
        guard !opening, things.isEmpty == false else { return }
        reading = true
        ask(["do": "pick", "spot": [spot.x, spot.y]]) { [weak self] answer, _ in
            guard let self else { return }
            guard let name = answer["name"] as? String else { self.leave(); return }
            let line = (answer["outline"] as? [[Double]] ?? []).compactMap { $0.count == 2 ? CGPoint(x: $0[0], y: $0[1]) : nil }
            self.take(Picked(name: name, title: answer["title"] as? String ?? Reader.plain(name), box: Thing.box(answer["box"]), line: line, only: answer["only"] as? String, spot: spot))
        }
    }
    func choose(_ name: String?) {
        guard let name, name != picked?.name, let one = way(to: name)?.last else { return }
        take(Picked(name: name, title: one.title, box: one.box, line: [], only: nil, spot: nil))
    }
    private func take(_ one: Picked) {
        problem = nil
        if one.name != picked?.name { fields = []; more = false }
        picked = one
        open.formUnion(way(to: one.name)?.dropLast().map(\.name) ?? [])
        traced(one)
        NSAccessibility.post(element: NSApp as Any, notification: .announcementRequested, userInfo: [.announcement: "\(one.title) picked", .priority: NSAccessibilityPriorityLevel.high.rawValue])
        if alone, one.only == nil { alone = false } else { read() }
    }
    func leave() { picked = nil; fields = []; reading = false; problem = nil; traced(nil) }

    /// The row in the hand that the controls write to.
    private var under = ""                                 // and the one that takes the changes, which the engine names
    private var row: String? { picked.map { alone ? $0.only ?? $0.name : $0.name } }

    private func read() {
        guard let row else { return }
        reading = true
        ask(["do": "fields", "name": row]) { [weak self] answer, _ in
            guard let self, self.row == row else { return }
            self.reading = false
            guard let said = answer["fields"] as? [[String: Any]] else { self.fields = []; self.problem = Bench.why(answer); return }
            self.under = answer["name"] as? String ?? row
            if !self.burst { self.fields = said.compactMap(Field.init) }
        }
    }

    // The hand.

    private static func put(_ value: Any?, _ way: ArraySlice<String>, in row: Hand) -> Hand {
        guard let key = way.first else { return row }
        var row = row
        if way.count == 1 { row[key] = value; return row }
        let deep = put(value, way.dropFirst(), in: row[key] as? Hand ?? [:])
        row[key] = deep.isEmpty ? nil : deep
        return row
    }
    private func way(_ field: Field) -> ArraySlice<String> { ArraySlice([under]+field.path.split(separator: ".").map(String.init)) }

    func isChanged(_ field: Field) -> Bool {
        var at: Any? = hand
        for key in way(field) { at = (at as? Hand)?[key] }
        return at != nil
    }

    func set(_ field: Field, _ value: Value) {
        guard let i = fields.firstIndex(where: { $0.path == field.path }), fields[i].value != value else { return }
        fields[i].value = value
        change(Bench.put(value.said, way(field), in: hand), field.title)
    }
    /// Back to what the scene itself says.
    func clear(_ field: Field) {
        stop()
        change(Bench.put(nil, way(field), in: hand), field.title)
        stop()
        read()
    }

    private func change(_ new: Hand, _ title: String) {
        if !burst { remember(title); burst = true }
        hand = new
        problem = nil
        rest?.cancel()
        let work = DispatchWorkItem { [weak self] in self?.stop() }
        rest = work
        DispatchQueue.main.asyncAfter(deadline: .now()+0.6, execute: work)
        draw(quick: true)
    }
    private func stop() {
        guard burst else { return }
        rest?.cancel(); burst = false
        save()
    }
    private func remember(_ title: String) {
        let was = hand, name = picked?.name
        undo?.registerUndo(withTarget: self) { bench in
            bench.stop()
            bench.remember(title)
            bench.hand = was
            bench.save()
            if let name, name != bench.picked?.name { bench.choose(name) } else { bench.read() }          // show what came back
            bench.draw(quick: true)
        }
        undo?.setActionName(title)
    }

    // The picture. While something moves it is a small one, and when it rests the full one follows.

    private var wanted: Bool?, busy = false, drawn = 0, settle: DispatchWorkItem?

    func draw(quick: Bool = false) {
        settle?.cancel()
        wanted = quick
        next()
    }

    private func next() {
        guard !busy, !opening, let quick = wanted else { return }
        wanted = nil
        guard !hand.isEmpty || view != nil else { show(nil, false); if !quick { look() } else { calm() }; return }          // the film's own frame says it best
        busy = true
        drawn += 1
        let mine = drawn
        DispatchQueue.main.asyncAfter(deadline: .now()+0.8) { [weak self] in if let self, self.busy, self.drawn == mine { self.slow = true } }
        let size = size(quick)
        var what: [String: Any] = ["box": [0, 0, 1, 1], "size": [Int(size.width), Int(size.height)]]
        if quick { what["quick"] = true }
        ask(what) { [weak self] answer, image in
            guard let self else { return }
            self.busy = false
            if self.slow { self.slow = false }
            if let image { self.show(image, quick); self.problem = nil } else { self.problem = Bench.why(answer) }
            if self.wanted != nil { self.next() } else if quick { self.calm() } else { self.look() }
        }
    }
    private func calm() {
        settle?.cancel()
        let work = DispatchWorkItem { [weak self] in self?.draw() }
        settle = work
        DispatchQueue.main.asyncAfter(deadline: .now()+0.25, execute: work)
    }

    /// The film stands at another second.
    func move(to time: Double) {
        guard abs(time-at) > 1e-4 else { return }
        at = time
        lose()
        draw(quick: true)
    }

    // Looking around.

    func turn(_ across: Double, _ up: Double) { stand { $0.turn(across, up) } }
    func closer(_ by: Double) { stand { $0.closer(by) } }
    private func stand(_ way: (inout Viewpoint) -> Void) {
        guard var now = view ?? own, trouble == nil || !things.isEmpty else { return }
        way(&now)
        view = now
        lose()
        draw(quick: true)
    }
    func ownCamera() { guard view != nil else { return }; view = nil; lose(); draw(quick: true) }
    /// The picture moves under the line, so it goes until the engine says where the thing is now.
    private func lose() { picked?.line = []; picked?.spot = nil; traced(nil) }

    // A new take.

    func keep(as name: String?, _ done: @escaping (String?) -> Void) {           // why there is none, if there is none
        guard canKeep, !keeping else { return }
        stop()
        keeping = true
        let now = hand
        ask(["do": "keep", "name": name ?? NSNull()]) { [weak self] answer, _ in
            guard let self else { return }
            self.keeping = false
            guard answer["file"] is String else { self.problem = Bench.why(answer); return done(self.problem) }
            self.kept = now
            self.made = answer["take"] as? String
            self.save()
            self.objectWillChange.send()
            done(nil)
        }
    }
}
