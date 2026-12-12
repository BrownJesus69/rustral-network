//! Shell completion script generator (`rustral completions powershell|bash|zsh`).

use std::io::{self, Write};

use anyhow::Result;
use clap::{Args, Command, CommandFactory, ValueEnum};

use crate::Cli;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum CompletionShell {
    /// Windows PowerShell / PowerShell Core (`Register-ArgumentCompleter`).
    Powershell,
    /// GNU Bash completion script.
    Bash,
    /// Zsh completion function (`#compdef rustral`).
    Zsh,
}

/// Arguments for `rustral completions`.
#[derive(Debug, Args)]
pub(crate) struct CompletionsArgs {
    /// Target shell (`powershell`, `bash`, or `zsh`).
    #[arg(value_enum)]
    pub shell: CompletionShell,
}

pub(crate) fn run_completions(args: CompletionsArgs) -> Result<()> {
    let cmd = Cli::command();
    let script = render_completions(&cmd, args.shell);
    let mut stdout = io::stdout().lock();
    stdout.write_all(script.as_bytes())?;
    stdout.flush()?;
    Ok(())
}

fn render_completions(cmd: &Command, shell: CompletionShell) -> String {
    match shell {
        CompletionShell::Powershell => render_powershell(cmd),
        CompletionShell::Bash => render_bash(cmd),
        CompletionShell::Zsh => render_zsh(cmd),
    }
}

fn collect_flags(cmd: &Command) -> Vec<String> {
    let mut flags = Vec::new();
    for arg in cmd.get_arguments() {
        if let Some(long) = arg.get_long() {
            flags.push(format!("--{long}"));
        }
        if let Some(short) = arg.get_short() {
            flags.push(format!("-{short}"));
        }
    }
    flags.sort();
    flags.dedup();
    flags
}

fn collect_subcommands(cmd: &Command) -> Vec<(String, String)> {
    cmd.get_subcommands()
        .filter(|sc| !sc.is_hide_set())
        .map(|sc| {
            let about = sc.get_about().map(ToString::to_string).unwrap_or_default();
            (sc.get_name().to_owned(), about)
        })
        .collect()
}

struct CommandEntry {
    path: Vec<String>,
    flags: Vec<String>,
    subs: Vec<(String, String)>,
}

fn collect_command_paths(cmd: &Command, prefix: &[String], out: &mut Vec<CommandEntry>) {
    let flags = collect_flags(cmd);
    let subs = collect_subcommands(cmd);
    out.push(CommandEntry {
        path: prefix.to_vec(),
        flags,
        subs,
    });
    for sc in cmd.get_subcommands() {
        if sc.is_hide_set() {
            continue;
        }
        let mut next = prefix.to_vec();
        next.push(sc.get_name().to_owned());
        collect_command_paths(sc, &next, out);
    }
}

fn render_bash(cmd: &Command) -> String {
    let mut entries = Vec::new();
    collect_command_paths(cmd, &[], &mut entries);

    let mut out = String::from(
        "# bash completion for rustral\n\
         _rustral() {\n\
         \x20\x20local cur prev words cword\n\
         \x20\x20cur=\"${COMP_WORDS[COMP_CWORD]}\"\n\
         \x20\x20local cmd=\"rustral\"\n\
         \x20\x20local i\n\
         \x20\x20for ((i=1; i<COMP_CWORD; i++)); do\n\
         \x20\x20\x20\x20case \"${COMP_WORDS[i]}\" in\n\
         \x20\x20\x20\x20\x20\x20-*) ;;\n\
         \x20\x20\x20\x20\x20\x20*) cmd=\"${cmd}__${COMP_WORDS[i]}\" ;;\n\
         \x20\x20\x20\x20esac\n\
         \x20\x20done\n\
         \x20\x20case \"$cmd\" in\n",
    );

    for CommandEntry { path, flags, subs } in &entries {
        let key = if path.is_empty() {
            "rustral".to_owned()
        } else {
            format!("rustral__{}", path.join("__"))
        };
        let mut words: Vec<String> = subs.iter().map(|(n, _)| n.clone()).collect();
        words.extend(flags.iter().cloned());
        out.push_str(&format!(
            "    {key})\n      COMPREPLY=( $(compgen -W \"{}\" -- \"$cur\") )\n      return 0\n      ;;\n",
            words.join(" ")
        ));
    }

    out.push_str(
        "  esac\n\
         }\n\
         complete -F _rustral rustral\n",
    );
    out
}

fn render_zsh(cmd: &Command) -> String {
    let mut entries = Vec::new();
    collect_command_paths(cmd, &[], &mut entries);

    let mut out = String::from(
        "#compdef rustral\n\n\
         _rustral() {\n\
         \x20\x20local cmd=\"rustral\"\n\
         \x20\x20local word\n\
         \x20\x20for word in \"${words[@]:1:$((CURRENT-2))}\"; do\n\
         \x20\x20\x20\x20[[ \"$word\" == -* ]] && continue\n\
         \x20\x20\x20\x20cmd=\"${cmd}__${word}\"\n\
         \x20\x20done\n\
         \x20\x20case \"$cmd\" in\n",
    );

    for CommandEntry { path, flags, subs } in &entries {
        let key = if path.is_empty() {
            "rustral".to_owned()
        } else {
            format!("rustral__{}", path.join("__"))
        };
        out.push_str(&format!("    {key})\n      local -a items=(\n"));
        for (name, about) in subs {
            let escaped = about.replace('\'', "'\"'\"'").replace(':', "\\:");
            out.push_str(&format!("        '{name}:{escaped}'\n"));
        }
        for flag in flags {
            out.push_str(&format!("        '{flag}'\n"));
        }
        out.push_str("      )\n      _describe 'rustral' items\n      ;;\n");
    }

    out.push_str(
        "  esac\n\
         }\n\n\
         _rustral \"$@\"\n",
    );
    out
}

fn render_powershell(cmd: &Command) -> String {
    let mut entries = Vec::new();
    collect_command_paths(cmd, &[], &mut entries);

    let mut out = String::from(
        "# PowerShell completion for rustral\n\
         Register-ArgumentCompleter -Native -CommandName 'rustral' -ScriptBlock {\n\
         \x20\x20param($wordToComplete, $commandAst, $cursorPosition)\n\
         \x20\x20$elements = $commandAst.CommandElements | Select-Object -Skip 1\n\
         \x20\x20$cmd = 'rustral'\n\
         \x20\x20foreach ($el in $elements) {\n\
         \x20\x20\x20\x20$text = $el.Extent.Text\n\
         \x20\x20\x20\x20if ($text -eq $wordToComplete -or $text.StartsWith('-')) { continue }\n\
         \x20\x20\x20\x20$cmd = \"$cmd;$text\"\n\
         \x20\x20}\n\
         \x20\x20$completions = switch ($cmd) {\n",
    );

    for CommandEntry { path, flags, subs } in &entries {
        let key = if path.is_empty() {
            "rustral".to_owned()
        } else {
            format!("rustral;{}", path.join(";"))
        };
        out.push_str(&format!("    '{key}' {{\n"));
        for (name, about) in subs {
            let tip = if about.is_empty() { name } else { about }.replace('\'', "''");
            out.push_str(&format!(
                "      [System.Management.Automation.CompletionResult]::new('{name}', '{name}', 'ParameterValue', '{tip}')\n"
            ));
        }
        for flag in flags {
            out.push_str(&format!(
                "      [System.Management.Automation.CompletionResult]::new('{flag}', '{flag}', 'ParameterName', '{flag}')\n"
            ));
        }
        out.push_str("    }\n");
    }

    out.push_str(
        "  }\n\
         \x20\x20$completions | Where-Object { $_.CompletionText -like \"$wordToComplete*\" }\n\
         }\n",
    );
    out
}
