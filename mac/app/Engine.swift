import AppleArchive
import Foundation
import System

/// The engine that comes packed inside the app, with its own Python and its renderer already built.
/// What puts the engine down or starts it is here.
enum Engine {
    static let packed = Bundle.main.path(forResource: "Engine", ofType: "aar")
    static let version = Bundle.main.object(forInfoDictionaryKey: "AshenEngine") as? String
    static let home = NSHomeDirectory()+"/Ashen"
    private static let note = "/.ashen-app"                    // which engine the app put there

    private static let disk = FileManager.default

    /// Whether the app put an engine in this folder that is older than the one it carries. Versions begin with their time.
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

    /// A new engine for a folder that has one. Only what belongs to the engine is exchanged: the folder, the takes and
    /// everything people and agents put there stay where they are. The old engine goes to the Trash.
    static func renew(_ folder: String) throws {
        let fresh = try unpack(beside: folder)
        var old = folder+" old engine", moves: [(from: String, to: String)] = []
        if disk.fileExists(atPath: old) { old += " "+UUID().uuidString.prefix(4) }
        func move(_ from: String, _ to: String) throws { try disk.moveItem(atPath: from, toPath: to); moves.append((from, to)) }
        func exchange(_ part: String) throws {
            try disk.createDirectory(atPath: old+part, withIntermediateDirectories: true)
            // The note goes last, so an update that was cut off is offered again.
            for name in try disk.contentsOfDirectory(atPath: fresh+part).map({ part+"/"+$0 }).sorted(by: { $1 == note && $0 != note }) {
                if ["/.build", "/examples"].contains(name), disk.fileExists(atPath: folder+name) { try exchange(name); continue }
                if disk.fileExists(atPath: folder+name) { try move(folder+name, old+name) }
                try move(fresh+name, folder+name)
            }
        }
        do { try exchange("") } catch {
            for (from, to) in moves.reversed() { try disk.moveItem(atPath: to, toPath: from) }
            try? disk.removeItem(atPath: fresh)
            try? disk.removeItem(atPath: old)                  // everything is back, so these hold only the new engine and empty folders
            throw error
        }
        try? disk.removeItem(atPath: fresh)
        try? disk.trashItem(at: URL(fileURLWithPath: old), resultingItemURL: nil)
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
