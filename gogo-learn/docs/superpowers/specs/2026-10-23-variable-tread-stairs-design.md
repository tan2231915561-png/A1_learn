# Variable tread stairs continuation

The user authorized replacing 30% of the existing stair allocation with stairs whose tread depth is sampled uniformly from 0.20 to 0.40 m once per generated tile. Every step within a tile keeps that depth. Step heights retain the existing difficulty-dependent 0.05–0.23 m range, border, platform and closed box construction. Width means fore/aft tread depth, not lateral stair span.

Keep flat terrain at 25% and complex terrain at 75%. Split each original stair direction 70/30 into fixed/variable treads: 18.375% fixed downstairs, 7.875% variable downstairs, 18.375% fixed upstairs, 7.875% variable upstairs. Other families retain their existing 22.5%. The 200-column grid quantizes proportions; report actual counts as well as configured proportions.

Insert each variable family directly after its fixed parent so all saved column indices retain their original terrain family and stair direction. Restore the exact level/type arrays and command curriculum from the latest verified checkpoint, model_57988.pt. Preserve rewards, AMP 0.2/task 0.8, bounded rough, action penalties, dynamics, observations, CENet and optimizer states. Register separate train/play tasks so old experiments remain reproducible.

Use the installed IsaacLab stair mesh functions after copying the config and sampling depth. Test endpoint geometry, reproducibility, unchanged height increments, closed finite boxes, family shares and column identity. Validate actual saved env/agent configs, restored states, optimizer/model updates and new-family event tags before reporting launch. A scoped inference script must select only the current run's latest numeric checkpoint. No scheduled tasks, automated reward changes or GUI inference.

Training budget is selected separately by the user; it is additional saved updates with inclusive iteration labels source..source+budget-1.
