import AVFoundation
import Speech
import SwiftUI

/// What is said while somebody directs a film that may not be there yet. It lies in the Ashen the person watches, a line for
/// everything said. The app writes the person's lines, `agent say` those of the agent, and `agent listen` who took it on.
final class Talk: ObservableObject {
    struct Line: Identifiable, Equatable { let id: Int, says: String, mine: Bool, when: Double }

    let id: String, home: String, file: String
    @Published private(set) var lines: [Line] = []
    @Published var picked: Session? { didSet { Talk.save(picked, "picked."+id) } }        // whom the person chose. It stays until they choose again
    @Published var holder: Session? { didSet { Talk.save(holder, "directs."+id) } }       // who has the film: took it on, or was told first
    var to: Session? { picked ?? holder }
    @Published private(set) var heard = true                    // the agent has what was said last
    @Published var words = "" { didSet { UserDefaults.standard.set(words.isEmpty ? nil : words, forKey: "words."+id) } }          // until it lies there for the agent, or is taken back
    @Published var whole = false                                // all of it is shown, not only what was said last
    @Published var ear = Ear.State.off
    @Published var why: String?
    @Published var asks = 0                                     // the line wants the keyboard
    @Published var shows = false                                // there is a picture
    private(set) var takes = Set<String>(), began = 0.0
    private var others = [String: Double](), seeks = false            // others: takes nobody is known to have drawn, and since when they are here
    private var past = Set<String>()                                  // what was begun for something else
    private var size = 0, row = 0, last: String?, taken = Set<String>()          // what of the file is read

    var isNew: Bool { lines.isEmpty }
    var said: Line? { lines.last { $0.mine } }
    var answer: Line? { lines.last { !$0.mine } }

    private init(_ id: String, _ home: String) {
        self.id = id; self.home = home; file = Talk.folder(home)+id+".jsonl"
        picked = Talk.saved("picked."+id); holder = Talk.saved("directs."+id)
        words = UserDefaults.standard.string(forKey: "words."+id) ?? ""
        read()
        if began == 0 { began = Date().timeIntervalSince1970 }
    }

    static func saved(_ key: String) -> Session? { UserDefaults.standard.data(forKey: key).flatMap { try? PropertyListDecoder().decode(Session.self, from: $0) } }
    private static func save(_ one: Session?, _ key: String) { if let one, let data = try? PropertyListEncoder().encode(one) { UserDefaults.standard.set(data, forKey: key) } }

    private static func folder(_ home: String) -> String { home+"/takes/.live/talk/" }

    /// The one that goes on, or a blank one.
    static func last(in home: String) -> Talk { UserDefaults.standard.string(forKey: "directing."+home).map { Talk($0, home) } ?? blank(in: home) }
    static func blank(in home: String) -> Talk {
        let day = DateFormatter(); day.locale = Locale(identifier: "en_US_POSIX"); day.dateFormat = "yyyy-MM-dd-HHmmss"
        let id = day.string(from: Date())+"-"+UUID().uuidString.prefix(4).lowercased()
        UserDefaults.standard.set(id, forKey: "directing."+home)          // it goes on also before its first word
        return Talk(id, home)
    }

    /// Read on when something was written. True when there is something new.
    @discardableResult func read() -> Bool {
        var s = stat()
        guard stat(file, &s) == 0, Int(s.st_size) > size, let from = FileHandle(forReadingAtPath: file) else { return false }
        defer { try? from.close() }
        // Only what was added since, and only whole lines of it.
        guard (try? from.seek(toOffset: UInt64(size))) != nil, let data = try? from.readToEnd(), let end = data.lastIndex(of: 10) else { return false }
        size += end+1-data.startIndex
        var lines = self.lines, by: Session?
        for one in data[...end].split(separator: 10) {
            row += 1
            guard let d = (try? JSONSerialization.jsonObject(with: one)) as? [String: Any] else { continue }
            let when = d["when"] as? Double ?? 0
            if began == 0 || when > 0 && when < began { began = when }
            if let take = d["take"] as? String { takes.insert(take) }
            if let old = d["past"] as? [String] { past.formUnion(old) }
            if let note = d["took"] as? String {
                taken.insert(note)
                if let one = d["by"] as? [String: Any], let who = Session.read([one], one["root"] as? String ?? home).first { by = who }
            }
            if let says = d["says"] as? String {
                lines.append(Line(id: row, says: String(says.prefix(600)), mine: d["by"] == nil, when: when))
                if let note = d["id"] as? String { last = note }
            }
        }
        if lines != self.lines { self.lines = lines }
        let heard = last.map(taken.contains) ?? true
        if heard != self.heard { self.heard = heard }
        if let by, by.id != holder?.id { holder = by }                // whoever took it on has it from now on, unless the person chose
        return true
    }

    @discardableResult func add(_ rows: [String: Any]...) -> Bool { add(rows) }
    private func add(_ rows: [[String: Any]]) -> Bool {
        guard Talk.write(rows, file) else { return false }
        read()
        return true
    }
    /// It lies there before the first word goes off, for whoever gets that answers here.
    func begin() -> Bool { Reader.stamp(file) != nil || add(["past": past.sorted()]) }

    private static func write(_ rows: [[String: Any]], _ file: String) -> Bool {
        let now = (Date().timeIntervalSince1970*1000).rounded()/1000
        var data = Data()
        for row in rows {
            guard let one = try? JSONSerialization.data(withJSONObject: row.merging(["when": now]) { $1 }, options: [.withoutEscapingSlashes]) else { return false }
            data += one+[10]
        }
        try? Reader.files.createDirectory(atPath: (file as NSString).deletingLastPathComponent, withIntermediateDirectories: true)
        let out = open(file, O_WRONLY | O_APPEND | O_CREAT, 0o644)
        guard out >= 0 else { return false }
        defer { close(out) }
        return data.withUnsafeBytes { Darwin.write(out, $0.baseAddress, $0.count) } == data.count
    }

    /// What was drawn for this talk: by the one who took it on, since it began.
    func mine(_ works: [Work]) -> [Take] { works.flatMap(\.takes).filter { takes.contains($0.path) && !$0.isCheck } }

    /// A picture that was begun before this film is not of it, however late it is done.
    func leave(_ runs: [Running]) { for run in runs where run.began < began { past.insert(run.folder) } }

    /// Look for its pictures among the new ones, away from the main thread. Who drew a picture is written a moment after the picture.
    func seek(_ works: [Work], on queue: DispatchQueue, _ found: @escaping () -> Void) {
        guard let to, !seeks else { return }
        let now = Date().timeIntervalSince1970
        let new = works.flatMap(\.takes).filter { take in
            let date = take.date.timeIntervalSince1970
            guard date >= began, !takes.contains(take.path), !past.contains(take.path) else { return false }
            guard let since = others[take.path] else { others[take.path] = now; return true }
            return now-since < 20 && now-date < 60                     // of an old one it is known at once or never
        }
        guard !new.isEmpty else { return }
        seeks = true
        queue.async { [home] in
            let roots = Library.homes(home), mine = new.filter { Picture.of($0).contains { $0.makers(roots).contains { $0.id == to.id } } }.map(\.path)
            DispatchQueue.main.async { [weak self] in
                guard let self else { return }
                self.seeks = false
                let new = mine.filter { self.takes.insert($0).inserted }
                guard !new.isEmpty else { return }
                new.forEach { self.others[$0] = nil }
                _ = self.add(new.map { ["take": $0] })
                found()
            }
        }
    }
    func isBy(_ run: Running) -> Bool { to.map { to in run.began >= began && run.who.contains { $0.id == to.id } } ?? false }
    var isWaitingForMaker: Bool { let now = Date().timeIntervalSince1970; return others.values.contains { now-$0 < 20 } }

    /// Write a line into a talk that may not be the one that goes on now.
    static func add(_ line: [String: Any], to id: String, in home: String) { _ = write([line], folder(home)+id+".jsonl") }
}

/// Words that are spoken, turned into writing on this Mac. Nothing of it leaves the Mac. After a short rest what was said goes off, and it listens on.
final class Ear {
    enum State: Equatable { case off, on, no(String) }
    var hears: (String, Bool) -> Void = { _, _ in }, turned: (State) -> Void = { _ in }

    /// Where the sound goes. It comes on a thread of its own, and between two stretches of speech it waits here.
    private final class Sink {
        private let lock = NSLock()
        private var ask: SFSpeechAudioBufferRecognitionRequest?, kept: [AVAudioPCMBuffer] = []
        func take(_ sound: AVAudioPCMBuffer) {
            lock.lock(); defer { lock.unlock() }
            if let ask { ask.append(sound) } else if kept.count < 200 { kept.append(sound) }
        }
        func turn(to new: SFSpeechAudioBufferRecognitionRequest?, forget: Bool = false) {
            lock.lock(); defer { lock.unlock() }
            ask?.endAudio()
            ask = new
            if forget { kept = [] }
            if let new { kept.forEach(new.append); kept = [] }
        }
    }

    private let engine = AVAudioEngine(), sink = Sink()
    private var maker: SFSpeechRecognizer?, task: SFSpeechRecognitionTask?, rest: Timer?
    private var on = false, asked = false, shut = false, ends = false, words = "", round = 0, failed = 0
    private static let pause = 1.6, last = 1.2                       // seconds without a new word, and those left for the last corrections

    func toggle() { on || asked ? stop() : start() }

    private func start() {
        guard !App.quiet, !shut else { return }
        asked = true
        SFSpeechRecognizer.requestAuthorization { may in
            AVCaptureDevice.requestAccess(for: .audio) { hears in
                DispatchQueue.main.async { [self] in
                    guard asked else { return }                      // called off while the question was open
                    asked = false
                    guard !on else { return }
                    guard may == .authorized, hears else { turned(.no("Ashen may not listen. System Settings, Privacy & Security, has it under Microphone and Speech Recognition.")); return }
                    guard let maker = SFSpeechRecognizer(), maker.supportsOnDeviceRecognition else { turned(.no("This Mac cannot turn speech into words by itself yet. Turn on Dictation in System Settings, Keyboard, then try again.")); return }
                    self.maker = maker
                    let input = engine.inputNode, form = input.outputFormat(forBus: 0), sink = sink
                    guard form.sampleRate > 0, form.channelCount > 0 else { turned(.no("There is no microphone.")); return }
                    input.installTap(onBus: 0, bufferSize: 2048, format: form) { sound, _ in sink.take(sound) }
                    engine.prepare()
                    do { try engine.start() } catch { input.removeTap(onBus: 0); turned(.no("The microphone does not answer.")); return }
                    on = true; failed = 0
                    next()
                    turned(.on)
                }
            }
        }
    }

    /// One stretch of speech after the other.
    private func next() {
        guard on, let maker else { return }
        round += 1
        rest?.invalidate(); rest = nil; task?.cancel()
        let mine = round, ask = SFSpeechAudioBufferRecognitionRequest(), since = Date()
        ask.requiresOnDeviceRecognition = true
        ask.shouldReportPartialResults = true
        ask.contextualStrings = ["Ashen", "camera", "close-up", "dolly", "pan", "tilt", "cut", "roll"]
        words = ""; ends = false
        sink.turn(to: ask)
        task = maker.recognitionTask(with: ask) { [weak self] result, error in
            DispatchQueue.main.async {
                guard let self, self.on, mine == self.round else { return }
                if let said = result?.bestTranscription.formattedString, !said.isEmpty, said != self.words {
                    self.words = said
                    self.hears(said, false)
                    guard mine == self.round else { return }         // the person writes now
                    if !self.ends { self.wait(Ear.pause) { $0.end() } }
                }
                guard error != nil || result?.isFinal == true else { return }
                if !self.words.isEmpty { self.failed = 0; self.over(); return }
                // It gives up after a long silence, and listens again. What fails at once, time after time, does not get better by itself.
                self.failed = error != nil && Date().timeIntervalSince(since) < 2 ? self.failed+1 : 0
                if self.failed < 5 { self.wait(0.4) { $0.next() } }
                else { self.stop(); self.turned(.no("Speech recognition keeps failing. Click the microphone to try again.")) }
            }
        }
    }
    private func wait(_ seconds: Double, _ then: @escaping (Ear) -> Void) {
        rest?.invalidate()
        rest = .scheduledTimer(withTimeInterval: seconds, repeats: false) { [weak self] _ in self.map(then) }
    }

    /// Nothing more comes. The last corrections may.
    private func end() {
        ends = true
        sink.turn(to: nil)
        wait(Ear.last) { $0.over() }
    }
    private func over() {
        let said = words, mine = round
        words = ""
        if !said.isEmpty { hears(said, true) }
        if mine == round { next() }
    }

    /// What was said up to now goes off as it is.
    func finish() { if on, !words.isEmpty { over() } }

    /// The app ends. It does not listen again.
    func close() { shut = true; stop() }

    /// What was said up to now went off already, or somebody goes on by hand.
    func drop() { if on { task?.cancel(); sink.turn(to: nil, forget: true); next() } }

    func stop() {
        asked = false
        guard on else { return }
        on = false; round += 1
        rest?.invalidate(); rest = nil
        engine.stop(); engine.inputNode.removeTap(onBus: 0)
        sink.turn(to: nil, forget: true)
        task?.cancel(); task = nil
        turned(.off)
    }
}

/// The set before anything stands on it.
struct Blank: View {
    var body: some View {
        GeometryReader { room in
            ZStack {
                Color(red: 0.035, green: 0.035, blue: 0.04)
                Circle().fill(RadialGradient(stops: (0...8).map { i in let x = Double(i)/8; return .init(color: Color(red: 1, green: 0.86, blue: 0.68).opacity(0.17*pow(1-x, 1.7)), location: x) }, center: .center, startRadius: 0, endRadius: room.size.width*0.38))
                    .frame(width: room.size.width*0.76, height: room.size.width*0.76).scaleEffect(y: 0.22).position(x: room.size.width/2, y: room.size.height*0.6)
            }
        }
        .ignoresSafeArea()
    }
}

/// One line to talk into, and what the agent says to it. The rest of the window is the picture.
struct Director: View {
    @ObservedObject var face: Looks
    @ObservedObject var talk: Talk
    @FocusState private var typing: Bool

    private var hears: Bool { talk.ear == .on }
    var body: some View {
        VStack(spacing: 12) {
            if talk.whole { all } else { last }
            VStack(spacing: 12) { line; foot }.contentShape(Rectangle()).onTapGesture {}          // beside the buttons is not in the picture
        }
        .foregroundStyle(.white)
        .frame(width: face.wide)
        .animation(.easeInOut(duration: 0.22), value: talk.lines)
        .animation(.easeInOut(duration: 0.22), value: talk.whole)
        .onAppear(perform: type)
        .onChange(of: talk.asks) { _ in type() }
    }

    /// The keyboard goes to the line, behind the words that stand there already.
    private func type() { DispatchQueue.main.async { if !typing { typing = true; DispatchQueue.main.async(execute: face.typing) } } }

    @ViewBuilder private var last: some View {
        if talk.isNew {
            Text("What do you want to see?").font(.system(size: 30, weight: .semibold)).tracking(-0.4).padding(.bottom, 6)
        } else {
            VStack(spacing: 5) {
                if let said = talk.said, (talk.answer?.id ?? -1) < said.id { Text(said.says).font(.system(size: 14)).foregroundStyle(.white.opacity(0.72)).lineLimit(2) }
                if let answer = talk.answer { Text(answer.says).font(.system(size: 17, weight: .medium)).lineLimit(4).opacity((talk.said?.id ?? -1) > answer.id ? 0.55 : 1) }
            }
            .multilineTextAlignment(.center).fixedSize(horizontal: false, vertical: true)
            .shadow(color: .black.opacity(0.8), radius: 1.5, y: 0.5).shadow(color: .black.opacity(0.55), radius: 9)
            .contentShape(Rectangle()).onTapGesture { talk.whole = true }.help("Show everything that was said")
        }
    }

    private var all: some View {
        ScrollViewReader { roll in
            ScrollView(showsIndicators: false) {
                LazyVStack(spacing: 8) {
                    ForEach(talk.lines) { one in
                        Text(one.says).font(.system(size: 13)).textSelection(.enabled).fixedSize(horizontal: false, vertical: true)
                            .padding(.horizontal, 12).padding(.vertical, 7).background(.white.opacity(one.mine ? 0.2 : 0.08), in: RoundedRectangle(cornerRadius: 14, style: .continuous))
                            .frame(maxWidth: .infinity, alignment: one.mine ? .trailing : .leading).padding(one.mine ? .leading : .trailing, 60).id(one.id)
                    }
                }
                .padding(.horizontal, 14).padding(.top, 34).padding(.bottom, 14)
            }
            .frame(height: face.tall).glass(RoundedRectangle(cornerRadius: 20, style: .continuous))
            .overlay(alignment: .topTrailing) {
                Button { talk.whole = false } label: { Image(systemName: "chevron.down").font(.system(size: 11, weight: .bold)).frame(width: 28, height: 28).contentShape(Rectangle()) }
                    .buttonStyle(.plain).help("Only what was said last").accessibilityLabel("Only what was said last").padding(4)
            }
            .onAppear { roll.scrollTo(talk.lines.last?.id, anchor: .bottom) }
            .onChange(of: talk.lines) { roll.scrollTo($0.last?.id, anchor: .bottom) }
        }
    }

    private var line: some View {
        HStack(spacing: 8) {
            Button(action: face.hear) {
                Image(systemName: hears ? "mic.fill" : "mic").font(.system(size: 14, weight: .semibold)).foregroundStyle(hears ? Ember.colour : .white)
                    .frame(width: 32, height: 32).background(.white.opacity(hears ? 0.16 : 0), in: Circle()).contentShape(Circle())
            }
            .buttonStyle(.plain).help(hears ? "Stop listening" : "Talk. What you say goes off when you pause").accessibilityLabel(hears ? "Stop listening" : "Talk")
            TextField(hears ? "I am listening" : talk.isNew ? "A rainy street at night, somebody waits under a lamp" : "What should change?", text: Binding(get: { talk.words }, set: { if $0 != talk.words { talk.words = $0; face.typed() } }))
                .textFieldStyle(.plain).font(.system(size: 15)).focused($typing).onSubmit { face.tell(); DispatchQueue.main.async(execute: face.typing) }.onExitCommand { talk.words = ""; face.typed() }
            if talk.shows, talk.words.isEmpty {
                Button(action: face.roll) { Text("Roll").font(.system(size: 13, weight: .semibold)).padding(.horizontal, 14).frame(height: 28).background(.white.opacity(0.16), in: Capsule()).contentShape(Capsule()) }
                    .buttonStyle(.plain).help("Draw it for real")
            } else { Send(text: talk.words, act: face.tell) }
        }
        .padding(.leading, 6).padding(.trailing, 10).frame(height: 44)
        .glass(Capsule())
    }

    private var trouble: String? { if let why = talk.why { return why }; if case .no(let why) = talk.ear { return why }; return nil }
    private var foot: some View {
        let to = face.mail.director(talk), away = to?.here != true, deaf = !talk.reaches(to)
        return VStack(spacing: 6) {
            if let trouble { Text(trouble).multilineTextAlignment(.center).fixedSize(horizontal: false, vertical: true) }
            if deaf { older(to) }
            HStack(spacing: 10) {
                if !face.mail.people.isEmpty || talk.picked != nil {
                    Menu { ForEach(face.mail.people.filter(\.directs), id: \.id) { one in Toggle(one.name+one.state, isOn: Binding(get: { one.id == to?.id }, set: { _ in talk.picked = one; face.objectWillChange.send() })) } }
                        label: { Text(to?.name ?? "Whoever is free") }
                        .menuStyle(.borderlessButton).fixedSize()
                }
                if let does = face.status { HStack(spacing: 6) { Ember(alive: true); Text(does) } }
                else if away, !deaf, !talk.heard || talk.isNew {
                    Button(face.copied ? "Copied" : talk.picked.map { $0.name+" is away. Copy the line for it" } ?? "Nobody listens yet. Copy the line for your agent") {
                        Room.copy(Words.direct(talk.home)); face.copied = true
                        DispatchQueue.main.asyncAfter(deadline: .now()+2) { face.copied = false }
                    }.buttonStyle(.plain).underline()
                }
                else if !talk.heard, to?.listening != true { Text("hears it at its next step") }
                if !talk.isNew { Button("New film", action: face.fresh).buttonStyle(.plain).help("Begin with a blank set. This one stays in the library") }
            }
            .lineLimit(1)
        }
        .font(.system(size: 12)).foregroundStyle(.white.opacity(0.75)).monospacedDigit()
        .shadow(color: .black.opacity(0.7), radius: 4)
        .frame(minHeight: 18)
    }

    /// The Ashen that would get the words is from before there was directing. Nothing goes there.
    @ViewBuilder private func older(_ to: Session?) -> some View {
        let here = to.map { $0.root == talk.home } ?? true
        Text(here ? "The Ashen here is an older one and cannot hear you from Direct. Your words stay in the line."
                  : "\(to?.name ?? "That agent") works in an older Ashen that cannot hear you from Direct. Pick another, or ask it to update.")
            .multilineTextAlignment(.center).fixedSize(horizontal: false, vertical: true)
        if here {
            if Engine.packed != nil, Engine.isBehind(talk.home) || Engine.isGit(talk.home) { Button("Update the engine", action: face.renew).buttonStyle(.plain).underline() }
            else { Text("Ask your agent to update it.") }
        }
    }
}

extension Session {
    /// Its Ashen hears somebody who directs, and can answer.
    var directs: Bool { Session.directs(root) }
    static func directs(_ root: String) -> Bool { Reader.stamp(root+"/mac/studio/talk.py") != nil }
}

extension Talk {
    /// Whether words would arrive: with that agent, or left for whoever is free in the watched Ashen.
    func reaches(_ to: Session?) -> Bool { to?.directs ?? Session.directs(home) }
}

extension Mail {
    /// Who hears what is said: whom the person picked, also while away. Else who has the film, or whoever listens, the one that worked last first.
    func director(_ talk: Talk) -> Session? {
        if let picked = talk.picked, var one = one(of: [picked]) {
            if !Folder.isEngine(one.root) { one.root = talk.home }          // its worktree is gone. It listens in every checkout
            return one
        }
        let own = talk.holder.flatMap { sessions[$0.id] }.flatMap { $0.directs ? $0 : nil }
        if let own, own.here { return own }
        return sessions.values.filter { $0.listening && $0.directs }.max { $0.last < $1.last } ?? own.flatMap { $0.recent ? $0 : nil }
    }
}
