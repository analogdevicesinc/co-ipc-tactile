CO-IPC-Tactile documentation
============================

.. image:: static/logo/adi_coipctactile_logo.png
   :width: 600
   :align: center
   :alt: Analog Devices CO-IPC-Tactile logo

ADI CO-IPC-Tactile or "COntact-rich IPC-based tactile simulator" is the Analog Devices, Inc.
tactile sensing for NVIDIA Isaac Sim, using IPC surrogate physics for contact force extraction
and visualization and for cables and deformables.

.. toctree::
   :maxdepth: 2
   :caption: Introduction

   INTRO
   INSTALL

.. toctree::
   :maxdepth: 2
   :caption: Concepts

   IPC
   CONTACT_MODEL

.. toctree::
   :maxdepth: 2
   :caption: How-to Guides

   guides/IMPORTING_MESH
   guides/SINGLE_ENV

.. toctree::
   :maxdepth: 1
   :caption: Demos

   demos

.. toctree::
   :maxdepth: 2
   :caption: Surrogate Physics: IPC

   IPCWorld <api/adi_sensors.tactile.surrogate_physics.ipc.ipcworld>
   IPCObject <api/adi_sensors.tactile.surrogate_physics.ipc.ipcobject>
   IPCMesh <api/adi_sensors.tactile.surrogate_physics.ipc.ipcmesh>
   IPCTactile <api/adi_sensors.tactile.surrogate_physics.ipc.ipctactile>
   Constitutions <api/adi_sensors.tactile.surrogate_physics.ipc.constitutions.constitutions>
   Constitution Factory <api/adi_sensors.tactile.surrogate_physics.ipc.constitutions.constitution_factory>
   Mesh Settings <api/adi_sensors.tactile.surrogate_physics.ipc.mesh_settings>
   Interfaces <api/adi_sensors.tactile.surrogate_physics.interfaces>

.. toctree::
   :maxdepth: 1
   :caption: Surrogate Physics: USD

   USDMesh <api/adi_sensors.tactile.surrogate_physics.usd.usdmesh>

.. toctree::
   :maxdepth: 1
   :caption: Visualization

   Tactile Overlay <api/adi_sensors.tactile.tactileoverlay>
   Tactile Viz <api/adi_sensors.tactile.tactileviz>

.. toctree::
   :maxdepth: 1
   :caption: Assets & Utilities

   Cable <api/adi_sensors.assets.cable>
   Utils <api/adi_sensors.utils>

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
