import AppKit
import Security

/// A newer Ashen. This is the only place that goes online, and only in the app people download: once a day it reads a
/// small file from the newest release. It sends nothing about the person or their work. The menu turns it off.
enum Update {
    struct Newest: Decodable { let version: String }
    static let page = URL(string: "https://github.com/embwl0x/ashen-engine/releases/latest")!
    private static let files = page.absoluteString+"/download/Ashen-Mac-App"

    static var isDaily: Bool {
        get { UserDefaults.standard.object(forKey: "updates") as? Bool ?? true }
        set { UserDefaults.standard.set(newValue, forKey: "updates") }
    }
    private static let line: URLSession = {
        let how = URLSessionConfiguration.ephemeral
        how.httpAdditionalHeaders = ["User-Agent": "Ashen"]
        how.allowsConstrainedNetworkAccess = false
        return URLSession(configuration: how)
    }()

    /// Whether there is a newer Ashen, or nil when nobody could say. Once a day unless `now`.
    static func look(now: Bool = false, _ done: @escaping (Bool?) -> Void) {
        let last = UserDefaults.standard.double(forKey: "looked"), time = Date().timeIntervalSince1970
        guard let mine = Engine.version, now || isDaily && abs(time-last) > 86_400 else { return }
        UserDefaults.standard.set(time, forKey: "looked")
        line.dataTask(with: URLRequest(url: URL(string: files+".json")!, cachePolicy: .reloadIgnoringLocalCacheData)) { data, _, _ in
            let newest = data.flatMap { try? JSONDecoder().decode(Newest.self, from: $0) }
            DispatchQueue.main.async { done(newest.map { $0.version > mine }) }
        }.resume()
    }

    /// Fetch the newer app, make sure it comes from the same maker, put it where this one is and start it.
    static func install(_ failed: @escaping (Error) -> Void) {
        line.downloadTask(with: URL(string: files+".aar")!) { file, answer, error in
            do {
                guard let file, (answer as? HTTPURLResponse)?.statusCode ?? 200 == 200 else { throw error ?? URLError(.badServerResponse) }
                let here = Bundle.main.bundleURL
                let folder = try Engine.unpack(file.path, beside: here.path)
                defer { try? FileManager.default.removeItem(atPath: folder) }
                let fresh = URL(fileURLWithPath: folder+"/Ashen.app")
                try check(fresh)
                _ = try FileManager.default.replaceItemAt(here, withItemAt: fresh)
                DispatchQueue.main.async {
                    let how = NSWorkspace.OpenConfiguration()
                    how.createsNewApplicationInstance = true
                    how.arguments = ["-renew", "YES"]          // and the engine right after
                    NSWorkspace.shared.openApplication(at: here, configuration: how) { _, _ in DispatchQueue.main.async { NSApp.terminate(nil) } }
                }
            } catch { DispatchQueue.main.async { failed(error) } }
        }.resume()
    }

    /// The new app has to be whole, signed by whoever signed this one, and newer.
    private static func check(_ app: URL) throws {
        var me: SecCode?, mine: SecStaticCode?, rule: SecRequirement?, fresh: SecStaticCode?
        let strict = SecCSFlags(rawValue: kSecCSCheckAllArchitectures | kSecCSStrictValidate | kSecCSCheckNestedCode)
        guard SecCodeCopySelf([], &me) == errSecSuccess, let me, SecCodeCopyStaticCode(me, [], &mine) == errSecSuccess, let mine,
              SecCodeCopyDesignatedRequirement(mine, [], &rule) == errSecSuccess, let rule,
              SecStaticCodeCreateWithPath(app as CFURL, [], &fresh) == errSecSuccess, let fresh,
              SecStaticCodeCheckValidity(fresh, strict, rule) == errSecSuccess,
              let version = Bundle(url: app)?.object(forInfoDictionaryKey: "AshenEngine") as? String, version > Engine.version ?? "" else { throw CocoaError(.fileReadCorruptFile) }
    }
}
