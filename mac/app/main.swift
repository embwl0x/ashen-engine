import AppKit

final class App: NSObject, NSApplicationDelegate, NSWindowDelegate {
    private var window: NSWindow!, room: Room!, asked: String?

    /// ASHEN_QUIET=1 is for looking at the window from a script while somebody works: it stays behind every other window and never takes the keyboard.
    static let quiet = ProcessInfo.processInfo.environment["ASHEN_QUIET"] == "1"
    private func show() {
        guard App.quiet else { window.makeKeyAndOrderFront(nil); return }
        window.level = NSWindow.Level(NSWindow.Level.normal.rawValue-1)
        window.orderBack(nil)
    }

    func applicationDidFinishLaunching(_ note: Notification) {
        if !App.quiet, Place.moves() { return }
        window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1280, height: 720), styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView],
                          backing: .buffered, defer: false)
        window.title = "Ashen"
        window.titlebarAppearsTransparent = true
        window.titleVisibility = .hidden
        window.titlebarSeparatorStyle = .none
        window.appearance = NSAppearance(named: .darkAqua)
        window.backgroundColor = NSColor(srgbRed: 0.035, green: 0.035, blue: 0.04, alpha: 1)
        window.minSize = NSSize(width: 480, height: 320)
        window.collectionBehavior = [.fullScreenPrimary]
        window.isReleasedWhenClosed = false
        window.delegate = self
        room = Room(frame: window.contentLayoutRect)
        room.registerForDraggedTypes([.fileURL])
        window.contentView = room
        if !window.setFrameUsingName("Ashen") { window.center() }
        window.setFrameAutosaveName("Ashen")
        menu()
        show()
        window.makeFirstResponder(room.subviews.first)
        room.open(folder())
        if let asked, !Folder.isEngine(asked) { room.open(file: asked) }
        room.keepLooking()
    }

    /// The Ashen folder: the one it was opened with, the last one, or the one this app lives in.
    private func folder() -> String? {
        var tries = [asked, Folder.last].compactMap { $0 }
        var up = Bundle.main.bundleURL.deletingLastPathComponent()
        if Engine.packed == nil { tries.append(Engine.home) }          // the app people download asks which one they want
        while up.path != "/" { tries.append(up.path); up.deleteLastPathComponent() }
        return tries.first(where: Folder.isEngine)
    }

    func application(_ sender: NSApplication, openFiles files: [String]) {
        if let path = files.first { if room == nil { asked = path } else { if !Folder.isEngine(path) { show() }; room.open(file: path) } }          // which folder to watch may come from a script, and that never brings the window forward
        sender.reply(toOpenOrPrint: .success)
    }
    func windowWillClose(_ note: Notification) { room?.end() }
    func applicationWillTerminate(_ note: Notification) { room?.end() }
    func windowWillReturnUndoManager(_ window: NSWindow) -> UndoManager? { room.undo }
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { room != nil }          // not while it moves
    func applicationSupportsSecureRestorableState(_ app: NSApplication) -> Bool { true }
    func applicationDidBecomeActive(_ note: Notification) { room?.lookForUpdate() }
    func windowDidChangeOcclusionState(_ note: Notification) { room?.seen(window.occlusionState.contains(.visible)) }

    @objc func about() {
        let name = Engine.newest?.name
        NSApp.orderFrontStandardAboutPanel(options: name.map { [.applicationVersion: $0] } ?? [:])
    }

    private func menu() {
        let bar = NSMenu()
        func add(_ title: String, _ items: [(String, Selector?, String, NSEvent.ModifierFlags, AnyObject?)]) -> NSMenu {
            let menu = NSMenu(title: title)
            for (name, act, key, flags, target) in items {
                if name.isEmpty { menu.addItem(.separator()); continue }
                let item = NSMenuItem(title: name, action: act, keyEquivalent: key)
                item.keyEquivalentModifierMask = flags
                item.target = target
                menu.addItem(item)
            }
            let item = NSMenuItem()
            item.submenu = menu
            bar.addItem(item)
            return menu
        }
        let first = add("Ashen", [("About Ashen", #selector(App.about), "", .command, self), ("", nil, "", [], nil),
                          ("Hide Ashen", #selector(NSApplication.hide(_:)), "h", .command, nil),
                          ("Hide Others", #selector(NSApplication.hideOtherApplications(_:)), "h", [.command, .option], nil), ("", nil, "", [], nil),
                          ("Quit Ashen", #selector(NSApplication.terminate(_:)), "q", .command, nil)])
        if Engine.packed != nil {
            for (n, (name, act)) in [("Check for Updates…", #selector(Room.lookNow)), ("Check Every Day", #selector(Room.lookDaily(_:))), ("Update Without Asking", #selector(Room.updateSilently(_:)))].enumerated() {
                let item = NSMenuItem(title: name, action: act, keyEquivalent: "")
                item.target = room
                if n > 0 { item.state = (n == 1 ? Update.isDaily : Update.isSilent) ? .on : .off }
                first.insertItem(item, at: 1+n)
            }
        }
        _ = add("File", [("Open…", #selector(Room.showDrawer), "o", .command, room), ("Watch Another Folder…", #selector(Room.chooseFolder), "o", [.command, .shift], room), ("", nil, "", [], nil),
                         ("Keep as a New Take", #selector(Room.keep), "s", .command, room), ("Show in Finder", #selector(Room.finder), "r", .command, room), ("", nil, "", [], nil),
                         ("Close", #selector(NSWindow.performClose(_:)), "w", .command, nil)])
        _ = add("Edit", [("Undo", Selector(("undo:")), "z", .command, nil), ("Redo", Selector(("redo:")), "z", [.command, .shift], nil), ("", nil, "", [], nil), ("Cut", #selector(NSText.cut(_:)), "x", .command, nil), ("Copy", #selector(NSText.copy(_:)), "c", .command, nil),
                         ("Paste", #selector(NSText.paste(_:)), "v", .command, nil), ("Select All", #selector(NSText.selectAll(_:)), "a", .command, nil), ("", nil, "", [], nil),
                         ("Copy This Take", #selector(Room.copyPicture), "c", [.command, .shift], room), ("Copy the Line for Your Agent", #selector(Room.copyInvite), "", [], room)])
        _ = add("View", [("Go Live", #selector(Room.newest), "l", .command, room), ("Compare With the Take Before", #selector(Room.compare), "d", .command, room),
                         ("Change Things in the Picture", #selector(Room.adjust), "e", .command, room), ("Other Work", #selector(Room.showOthers), "", [], room), ("", nil, "", [], nil),
                         ("Play or Pause", #selector(Room.playPause), "p", .command, room), ("Sound On or Off", #selector(Room.mute), "", [], room), ("", nil, "", [], nil),
                         ("Closer", #selector(Room.closer), "+", .command, room), ("Farther", #selector(Room.farther), "-", .command, room), ("Whole Picture", #selector(Room.whole), "0", .command, room),
                         ("", nil, "", [], nil), ("Enter Full Screen", #selector(NSWindow.toggleFullScreen(_:)), "f", [.command, .control], nil)])
        NSApp.windowsMenu = add("Window", [("Minimize", #selector(NSWindow.performMiniaturize(_:)), "m", .command, nil), ("Zoom", #selector(NSWindow.performZoom(_:)), "", [], nil)])
        NSApp.mainMenu = bar
    }
}

let app = NSApplication.shared
let delegate = App()
app.delegate = delegate
app.setActivationPolicy(App.quiet ? .accessory : .regular)
app.run()
