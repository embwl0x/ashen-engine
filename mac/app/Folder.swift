import Foundation

/// Which folders the app may look into, and how it remembers them. Every folder comes from here, so this is the
/// one place to keep a bookmark instead of a path.
enum Folder {
    /// The Ashen folder the person chose last.
    static var last: String? {
        get { UserDefaults.standard.string(forKey: "folder") }
        set { UserDefaults.standard.set(newValue, forKey: "folder") }
    }

    /// Films that were drawn outside that folder.
    static var films: [String] {
        get { UserDefaults.standard.stringArray(forKey: "films") ?? [] }
        set { UserDefaults.standard.set(newValue, forKey: "films") }
    }

    /// The folders somebody opened, the last one first. They stay one click away.
    static var opened: [String] {
        get { (UserDefaults.standard.stringArray(forKey: "opened") ?? []).filter(FileManager.default.fileExists) }
        set { UserDefaults.standard.set(Array(newValue.prefix(12)), forKey: "opened") }
    }

    /// Whether a folder holds the engine.
    static func isEngine(_ path: String) -> Bool {
        FileManager.default.fileExists(atPath: path+"/run.sh") && FileManager.default.fileExists(atPath: path+"/mac/studio")
    }

    /// The Ashen a file lies in.
    static func around(_ path: String) -> String? {
        var up = URL(fileURLWithPath: path).deletingLastPathComponent()
        while up.path != "/" { if isEngine(up.path) { return up.path }; up.deleteLastPathComponent() }
        return nil
    }

    // Worktrees, read from the files git keeps about them.

    /// A path without links on the way, because that is how the system and the engine name it.
    static func real(_ path: String) -> String {
        guard let real = realpath(path, nil) else { return path }
        defer { free(real) }
        return String(cString: real)
    }

    /// The checkout a worktree belongs to, or the folder itself.
    static func main(of path: String) -> String {
        let path = real(path)
        guard let link = try? String(contentsOfFile: path+"/.git", encoding: .utf8), link.hasPrefix("gitdir: ") else { return path }
        let admin = link.dropFirst(8).trimmingCharacters(in: .whitespacesAndNewlines)
        guard let r = admin.range(of: "/.git/worktrees/") else { return path }
        return String(admin[..<r.lowerBound])
    }

    /// Where git writes when a worktree comes or goes.
    static func trees(of home: String) -> String { home+"/.git/worktrees" }

    static func worktrees(of home: String) -> [String] {
        Reader.list(trees(of: home)).sorted().compactMap { name in
            guard let link = try? String(contentsOfFile: "\(trees(of: home))/\(name)/gitdir", encoding: .utf8) else { return nil }
            let path = (link.trimmingCharacters(in: .whitespacesAndNewlines) as NSString).deletingLastPathComponent
            return isEngine(path) ? path : nil
        }
    }
}
