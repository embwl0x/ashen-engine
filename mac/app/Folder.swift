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

    /// The one whose engine answers about a file: the watched Ashen, or the worktree of it that the file lies in. No other
    /// folder ever names a program to run, whatever a receipt says and wherever a scene lies.
    static func engine(for path: String) -> String? { checkout(of: path) ?? last }
    static func checkout(of path: String) -> String? {
        let path = real(path)
        return last.flatMap { ([$0]+worktrees(of: $0)).filter { path.hasPrefix($0+"/") }.max { $0.count < $1.count } }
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
