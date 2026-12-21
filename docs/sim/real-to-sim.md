# Real-to-sim tuning
<!-- Copied from TRI-ML/raiden-sim@6196eee4a378 docs/guide/real-to-sim.md by scripts/sync_sim_docs.py. Edit it in raiden-sim, not here. -->

Much of the gap between the twins and the stations came from a few idiosyncrasies of the hardware, and of how a
rigid-body simulator handles soft fingers and small parts, rather than from geometry or calibration. Most of them
involve the gripper. The stations' Fin Ray fingers are soft and bend around what they hold, while the simulator models
them as rigid bodies; the contact model, the gripper reading reported to the policies, and the rendered fingers each
compensate for part of that difference. This page describes the idiosyncrasies that mattered and how each was handled.
Each change was first tested without a policy, by replaying real demonstrations' commands in simulation or by isolating
a single contact on a bench, and then with the trained policies running closed loop on the development initial
conditions.

## Gripper and arm

- **Force-limited gripper:** the stations' gripper effort saturates for any closure error above about 1% of its
  travel, so the gripper acts as a force limit of about 50 N rather than a position servo. The simulated gripper is
  driven the same way, at the measured speed of up to 4.6 travels per second.
- **Command delay:** the real arm reaches a commanded joint position about 117 ms later, while the simulated followers
  took 53 ms. A 60 ms command delay matches the measured lag.
- **Soft first touch:** with a contact as stiff at first touch as when pressed, a fast-closing finger gave a thin,
  light utensil a large impulse in one physics step and flung it out of the grasp. The finger contact now starts soft
  and reaches full stiffness 0.5 mm in, which cut these ejections from 45% to 3% in an ablation, with grasps and
  squeeze unchanged.
- **Pinch rotation:** a real finger presses a held part over a patch, and the friction across that patch keeps the
  part from rotating in the grasp. A rigid simulated finger touches the same part at nearly a single point, which
  resists sliding but not rotation, so a part held away from its centre of mass swings about the pinch. The coffee pod,
  held by its thin rim, tilted out of the fingers after lift-off. To restore that resistance, we added rolling friction
  to the finger contacts: a torque opposing rotation about each contact, sized for a contact patch of about 1 cm.
- **Simulated gripper reading:** the real Fin Ray fingers bend around what they hold, so the motor keeps closing after
  the fingertips stop, and the stations report a gripper position well below what the rigid simulated fingers reach on
  the same object. Policies see this reading as part of their state, so the simulated reading subtracts the deflection
  of a linear finger spring under the grip force. The spring's stiffness is fitted per task, and where needed per held
  object, so that simulated grasps report the readings the stations show for the same grasps.

## Appearance

- **Scenes:** each station's room is rendered from a Gaussian splat captured at that station, and the lighting and
  white balance are fitted to real camera frames. The wrist cameras also get a slight blur, since their real images are
  softer than a clean render.
- **Materials:** the colour and roughness of shiny or metallic objects, such as the utensils, the coffee maker and the
  bike parts, are set by matching renders to real images, since their reflections change how they look from each
  camera.
- **Deforming fingers:** because the simulated fingers are rigid, they stop one part-width apart on a held object, and
  the wrist camera of the holding arm sees a lit, parallel gap between them, which policies read as a missed grasp. On
  the stations the soft fingers close onto each other and around the part instead, meeting in a V. We therefore draw
  the fingers bending, in rendering only (figure below). For each frame, each finger is first drawn further closed than
  its rigid pose, by how far a real finger would bend under the current grip force. Where that would take the finger's
  contact face into the held object, the face is pushed back to the object's surface, found by casting rays from the
  face along its normal. The dent is spread along the face, as the finger's ribs carry it to their neighbours, and
  fades toward the finger's back, so the drawn finger wraps around the part as a real one does. This changes only the
  rendered images; the physics and contacts are untouched. The fingers are drawn at the closure given by the simulated
  gripper reading, so the images and the gripper state the policy receives agree.

![The holding wrist camera with the bike tool in the gripper: on the station, in simulation with the rigid fingers drawn as they collide, and with the fingers drawn bending](images/finray_wrap.jpg)

*Drawing the soft fingers bending closes the gap the wrist camera sees. The holding wrist camera with the bike tool in
the gripper, at a matched moment of the same initial condition: on the station (left), in simulation with the rigid
fingers drawn as they collide (middle), and with the fingers drawn bending around the handle (right). Only the
rendering differs between the middle and right columns.*

## Per-task tuning

The table lists the parameters tuned for individual tasks. Most came from replaying real demonstrations in simulation:
where a step that succeeded on the station failed in the replay at a tight fit, such as seating the coffee pod or
inserting the bread slice, we widened the clearance or lowered the friction at that contact. Threads needed a different
fix. Modelled as colliding geometry, a thread either jammed a cap set down straight or let a partly screwed-on cap be
knocked off by a light push. We therefore replace the thread's geometry with a constraint: once a cap sits on its
thread, aligned with the axis, it can only turn about that axis, and each turn moves it along the axis by the thread's
pitch, as a real thread does.

| Task | Tuned | Why |
|---|---|---|
| Make Coffee | Clearance and friction between the pod and its holder | A dropped pod could catch on the holder's rim and stay there, held by friction, where the real pod gives way and drops in. |
| Place Tea Bag In Teapot | Friction and stiffness of the teapot's contacts | The bag wedged in the infuser and held the lid up instead of sliding down. |
| Toast Bread | Friction of the toaster slot walls | A slice that arrived slightly off line jammed at the slot instead of sliding in. |
| Sort Utensils | Finger contact stiffness at first touch (see above) | Closing fingers flung thin utensils out of the grasp. |
| Build Sprinkler | Thread model: the constraint described above | Colliding thread geometry jammed the cap or let it be knocked off. |
| Bike Rotor Tool Use | The lock ring as its own part on a thread joint, with thread friction | Modelled as part of the hub, the ring could not be turned, so the robot had nothing to tighten. |
| Clean Up Spill | How far the drawn fingers close on the towel (rendering only) | A real towel compresses in the pinch so the fingers nearly close, while the simulated cloth keeps its thickness; the fingers are drawn closing further so the wrist camera shows them shut on the cloth, as on the station. |
| Sweep Beans | A stiff hinge between the dust pan and its handle | Held rigidly in simulation, a slightly tilted pan rode on one corner of its lip and the beans passed under it. In the real grasp the soft fingers let the pan roll a few degrees, so its lip settles flat on the mat; the hinge gives the simulated pan the same give. |
