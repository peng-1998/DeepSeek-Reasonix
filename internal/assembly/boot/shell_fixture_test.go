package boot

import (
	"os"
	"os/exec"
	"path/filepath"
	"runtime"

	"reasonix/internal/safety/sandbox"
)

// pinnedEffectShell pins the bash interpreter the effect fixtures run under: a
// bash on PATH on Unix, and the usual Git Bash install locations on Windows,
// where bash is installed but not necessarily exported to this process. The kind
// stays bash, so a fixture that spells a command in bash still exercises bash.
func pinnedEffectShell() *sandbox.Shell {
	return &sandbox.Shell{Kind: sandbox.ShellBash, Path: effectBashPath()}
}

func effectBashPath() string {
	if path, err := exec.LookPath("bash"); err == nil {
		return path
	}
	if runtime.GOOS == "windows" {
		for _, path := range []string{
			filepath.Join(os.Getenv("ProgramFiles"), "Git", "bin", "bash.exe"),
			filepath.Join(os.Getenv("ProgramFiles"), "Git", "usr", "bin", "bash.exe"),
			filepath.Join(os.Getenv("ProgramW6432"), "Git", "bin", "bash.exe"),
			filepath.Join(os.Getenv("LocalAppData"), "Programs", "Git", "bin", "bash.exe"),
		} {
			if info, err := os.Stat(path); err == nil && !info.IsDir() {
				return path
			}
		}
	}
	return "bash"
}
