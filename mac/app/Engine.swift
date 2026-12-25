import AppleArchive
import Foundation
import System

/// The engine that comes packed inside the app, with its own Python and its renderer already built.
/// What puts the engine down or starts it is here.
enum Engine {
    static let packed = Bundle.main.path(forResource: "Engine", ofType: "aar")
    static let version = Bundle.main.object(forInfoDictionaryKey: "AshenEngine") as? String
    static let home = NSHomeDirectory()+"/Ashen"
    private static let note = "/.ashen-app"                    // which engine a release put there
    /// Files of the engine that somebody had changed, and where they are now.
    struct Kept: Equatable { var names: [String], place: String }
    static let newest = version.map { Update.Newest(version: $0, name: Bundle.main.object(forInfoDictionaryKey: "AshenName") as? String, news: nil) }

    private static let disk = FileManager.default

    static func isOurs(_ folder: String) -> Bool { disk.fileExists(atPath: folder+note) }

    /// Whether a release put an engine in this folder that is older than the one it carries. Versions begin with their time.
    static func isOlder(_ folder: String) -> Bool {
        guard packed != nil, let version, let there = try? String(contentsOfFile: folder+note, encoding: .utf8) else { return false }
        return there.trimmingCharacters(in: .whitespacesAndNewlines) < version
    }

    /// Unpack beside the place it goes to, and move it there whole. A folder that is already there is never touched.
    static func install() throws -> String {
        var place = home, n = 2
        while disk.fileExists(atPath: place) { place = "\(home) \(n)"; n += 1 }
        try disk.moveItem(atPath: unpack(beside: place), toPath: place)
        return place
    }

    /// A new engine for a folder that has one. The engine does it itself, the same way as `./run.sh update`: takes, own files and
    /// changed ones stay. Gives back what became of files somebody had changed.
    static func renew(_ folder: String) throws -> Kept? {
        let fresh = try unpack(beside: folder+"/run.sh")       // inside, so that every step is only a move
        defer { try? disk.removeItem(atPath: fresh) }
        let run = Process(), say = Pipe()
        run.executableURL = URL(fileURLWithPath: fresh+"/.python/cpython/bin/python3.14")
        run.arguments = ["-I", "-B", fresh+"/mac/studio/update.py", "--put", fresh, folder]
        run.standardOutput = say
        run.standardError = FileHandle.nullDevice
        try run.run()
        let said = say.fileHandleForReading.readDataToEndOfFile()
        run.waitUntilExit()
        guard run.terminationStatus == 0, let done = try? JSONSerialization.jsonObject(with: said) as? [String: Any] else {
            throw Trouble(((try? JSONSerialization.jsonObject(with: said) as? [String: Any])?["error"] as? String).map { $0+"." } ?? "It stopped half way.")
        }
        guard let kept = done["kept"] as? [String], !kept.isEmpty, let place = done["in"] as? String else { return nil }
        return Kept(names: kept, place: place)
    }

    static func unpack(_ archive: String? = packed, beside place: String) throws -> String {
        let folder = "\((place as NSString).deletingLastPathComponent)/.ashen-\(UUID().uuidString.prefix(8))"
        try disk.createDirectory(atPath: folder, withIntermediateDirectories: true)
        do {
            guard let archive, let file = ArchiveByteStream.fileStream(path: FilePath(archive), mode: .readOnly, options: [], permissions: []),
                  let bytes = ArchiveByteStream.decompressionStream(readingFrom: file), let items = ArchiveStream.decodeStream(readingFrom: bytes),
                  let out = ArchiveStream.extractStream(extractingTo: FilePath(folder), flags: [.ignoreOperationNotPermitted]) else { throw CocoaError(.fileReadCorruptFile) }
            defer { try? out.close(); try? items.close(); try? bytes.close(); try? file.close() }
            _ = try ArchiveStream.process(readingFrom: items, writingTo: out)
        } catch {
            try? disk.removeItem(atPath: folder)               // only what was just unpacked
            throw error
        }
        return folder
    }

    /// The first film, so that there is something to watch at once. `done` hears whether it worked.
    static func first(in folder: String, _ done: @escaping (Bool) -> Void) {
        let run = Process()
        run.executableURL = URL(fileURLWithPath: folder+"/run.sh")
        run.arguments = ["agent", "render", "halo", "--fps", "30", "--soundtrack", "auto"]
        run.currentDirectoryURL = URL(fileURLWithPath: folder)
        run.standardOutput = FileHandle.nullDevice
        run.standardError = FileHandle.nullDevice
        run.terminationHandler = { run in DispatchQueue.main.async { done(run.terminationStatus == 0) } }
        do { try run.run() } catch { done(false) }
    }
}
