{
 "patcher": {
  "fileversion": 1,
  "appversion": {
   "major": 8,
   "minor": 6,
   "revision": 0,
   "architecture": "x64",
   "modernui": 1
  },
  "classnamespace": "box",
  "rect": [
   100,
   100,
   440,
   330
  ],
  "openinpresentation": 1,
  "default_fontsize": 12.0,
  "boxes": [
   {
    "box": {
     "id": "obj-title",
     "maxclass": "comment",
     "numinlets": 1,
     "numoutlets": 0,
     "patching_rect": [
      10,
      5,
      300,
      20
     ],
     "presentation": 1,
     "presentation_rect": [
      10,
      5,
      300,
      20
     ],
     "text": "MusicAI — type a prompt, press Return"
    }
   },
   {
    "box": {
     "id": "obj-edit",
     "maxclass": "textedit",
     "numinlets": 1,
     "numoutlets": 4,
     "patching_rect": [
      10,
      28,
      380,
      40
     ],
     "presentation": 1,
     "presentation_rect": [
      10,
      28,
      380,
      40
     ],
     "outlettype": [
      "",
      "int",
      "",
      ""
     ],
     "keymode": 1,
     "lines": 2
    }
   },
   {
    "box": {
     "id": "obj-prep",
     "maxclass": "newobj",
     "numinlets": 1,
     "numoutlets": 1,
     "patching_rect": [
      10,
      200,
      100,
      22
     ],
     "presentation": 1,
     "presentation_rect": [
      10,
      200,
      100,
      22
     ],
     "outlettype": [
      ""
     ],
     "text": "prepend prompt"
    }
   },
   {
    "box": {
     "id": "obj-ex1",
     "maxclass": "message",
     "numinlets": 2,
     "numoutlets": 1,
     "patching_rect": [
      10,
      75,
      185,
      22
     ],
     "presentation": 1,
     "presentation_rect": [
      10,
      75,
      185,
      22
     ],
     "outlettype": [
      ""
     ],
     "text": "prompt canción hipnótica en Fa menor"
    }
   },
   {
    "box": {
     "id": "obj-ex2",
     "maxclass": "message",
     "numinlets": 2,
     "numoutlets": 1,
     "patching_rect": [
      200,
      75,
      60,
      22
     ],
     "presentation": 1,
     "presentation_rect": [
      200,
      75,
      60,
      22
     ],
     "outlettype": [
      ""
     ],
     "text": "prompt vary"
    }
   },
   {
    "box": {
     "id": "obj-ex3",
     "maxclass": "message",
     "numinlets": 2,
     "numoutlets": 1,
     "patching_rect": [
      265,
      75,
      70,
      22
     ],
     "presentation": 1,
     "presentation_rect": [
      265,
      75,
      70,
      22
     ],
     "outlettype": [
      ""
     ],
     "text": "prompt analyze"
    }
   },
   {
    "box": {
     "id": "obj-health",
     "maxclass": "message",
     "numinlets": 2,
     "numoutlets": 1,
     "patching_rect": [
      340,
      75,
      50,
      22
     ],
     "presentation": 1,
     "presentation_rect": [
      340,
      75,
      50,
      22
     ],
     "outlettype": [
      ""
     ],
     "text": "health"
    }
   },
   {
    "box": {
     "id": "obj-node",
     "maxclass": "newobj",
     "numinlets": 1,
     "numoutlets": 2,
     "patching_rect": [
      10,
      230,
      240,
      22
     ],
     "presentation": 1,
     "presentation_rect": [
      10,
      230,
      240,
      22
     ],
     "outlettype": [
      "",
      ""
     ],
     "text": "node.script musicai_bridge.js @autostart 1"
    }
   },
   {
    "box": {
     "id": "obj-route",
     "maxclass": "newobj",
     "numinlets": 1,
     "numoutlets": 3,
     "patching_rect": [
      10,
      260,
      100,
      22
     ],
     "presentation": 1,
     "presentation_rect": [
      10,
      260,
      100,
      22
     ],
     "outlettype": [
      "",
      "",
      ""
     ],
     "text": "route text busy"
    }
   },
   {
    "box": {
     "id": "obj-set",
     "maxclass": "newobj",
     "numinlets": 1,
     "numoutlets": 1,
     "patching_rect": [
      10,
      290,
      70,
      22
     ],
     "presentation": 1,
     "presentation_rect": [
      10,
      290,
      70,
      22
     ],
     "outlettype": [
      ""
     ],
     "text": "prepend set"
    }
   },
   {
    "box": {
     "id": "obj-out",
     "maxclass": "message",
     "numinlets": 2,
     "numoutlets": 1,
     "patching_rect": [
      10,
      105,
      380,
      22
     ],
     "presentation": 1,
     "presentation_rect": [
      10,
      105,
      380,
      22
     ],
     "outlettype": [
      ""
     ],
     "text": ""
    }
   },
   {
    "box": {
     "id": "obj-busy",
     "maxclass": "led",
     "numinlets": 1,
     "numoutlets": 1,
     "patching_rect": [
      395,
      30,
      20,
      20
     ],
     "presentation": 1,
     "presentation_rect": [
      395,
      30,
      20,
      20
     ],
     "outlettype": [
      "int"
     ]
    }
   }
  ],
  "lines": [
   {
    "patchline": {
     "source": [
      "obj-edit",
      0
     ],
     "destination": [
      "obj-prep",
      0
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-prep",
      0
     ],
     "destination": [
      "obj-node",
      0
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-ex1",
      0
     ],
     "destination": [
      "obj-node",
      0
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-ex2",
      0
     ],
     "destination": [
      "obj-node",
      0
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-ex3",
      0
     ],
     "destination": [
      "obj-node",
      0
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-health",
      0
     ],
     "destination": [
      "obj-node",
      0
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-node",
      0
     ],
     "destination": [
      "obj-route",
      0
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-route",
      0
     ],
     "destination": [
      "obj-set",
      0
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-set",
      0
     ],
     "destination": [
      "obj-out",
      0
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-route",
      1
     ],
     "destination": [
      "obj-busy",
      0
     ]
    }
   }
  ],
  "dependency_cache": [
   {
    "name": "musicai_bridge.js",
    "bootpath": ".",
    "type": "TEXT",
    "implicit": 1
   }
  ]
 }
}