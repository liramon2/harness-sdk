import * as cdk from 'aws-cdk-lib';
import { Construct } from 'constructs';
import * as codebuild from 'aws-cdk-lib/aws-codebuild';
import * as iam from 'aws-cdk-lib/aws-iam';

const RUNNER_USER = 'runner';
const TOOL_CACHE = '/opt/hostedtoolcache';

export interface CodeBuildRunnerStackProps extends cdk.StackProps {
  /** CodeConnections connection created outside CDK; this stack only references it. */
  readonly connectionArn: string;

  /** HTTPS URL of the GitHub repository whose workflow jobs the runner picks up. */
  readonly repositoryUrl: string;

  /** Must match the `codebuild-<projectName>-...` label in the workflows' `runs-on`. */
  readonly projectName: string;

  /** GitHub user IDs allowed to start jobs; when empty, any actor GitHub queues a job for can. */
  readonly allowedActorIds?: string[];

  /** Run every job on a one-instance reserved macOS fleet; otherwise create a Linux project and a `-windows` one. */
  readonly macos?: boolean;
}

// Read only by jobs labeled buildspec-override:true. Machine-wide settings made here persist into the runner.
const WINDOWS_BUILDSPEC = codebuild.BuildSpec.fromObjectToYaml({
  version: '0.2',
  env: { shell: 'powershell.exe' },
  phases: {
    install: {
      commands: [
        // CodeBuild's working directory pushes deep repo and site-packages paths past Windows' 260-character limit.
        'git config --system core.longpaths true',
        'New-ItemProperty -Path HKLM:\\SYSTEM\\CurrentControlSet\\Control\\FileSystem -Name LongPathsEnabled -Value 1 -PropertyType DWORD -Force',
        // Git's Unix tools (grep, sed...), on PATH in GitHub's image; CodeBuild carries $env changes into the runner.
        '$env:Path = "$env:ProgramFiles\\Git\\bin;$env:ProgramFiles\\Git\\usr\\bin;$env:Path"',
      ],
    },
  },
}).toBuildSpec();

// Read only by jobs labeled buildspec-override:true; runs the Linux runner as a non-root user.
const LINUX_BUILDSPEC = codebuild.BuildSpec.fromObjectToYaml({
  version: '0.2',
  'run-as': RUNNER_USER,
  // The image sets HOME=/root, which the runner user cannot read; git writes its global config there.
  // rustup stays in the image's /root/.cargo (already on PATH); toolchains install fresh in the runner's home,
  // since rust-toolchain.toml pins a different version than the image ships.
  env: {
    variables: {
      HOME: `/home/${RUNNER_USER}`,
      CARGO_HOME: '/root/.cargo',
      RUSTUP_HOME: `/home/${RUNNER_USER}/.rustup`,
      // setup-python's builds load libpython from this path, so the MCP stdio test servers can start.
      // Set here, not on the project, because Windows builds would get this Linux path too.
      AGENT_TOOLSDIRECTORY: TOOL_CACHE,
    },
  },
  phases: {
    install: {
      'run-as': 'root',
      commands: [
        `id ${RUNNER_USER} || useradd -m ${RUNNER_USER}`,
        `echo '${RUNNER_USER} ALL=(ALL) NOPASSWD:ALL' > /etc/sudoers.d/${RUNNER_USER}`,
        `mkdir -p ${TOOL_CACHE} && chown ${RUNNER_USER} ${TOOL_CACHE}`,
        // The image installs rustup and other toolchains under /root; let the runner reach and update them.
        'chmod 711 /root',
        `chown -R ${RUNNER_USER} /root/.cargo`,
      ],
    },
  },
}).toBuildSpec();

// Read only by jobs labeled buildspec-override:true. AWS documents run-as as Linux-only, but CodeBuild's runner
// bootstrap hands the runner folder to the run-as user on every non-Windows OS; Homebrew refuses to run as root.
const MACOS_BUILDSPEC = codebuild.BuildSpec.fromObjectToYaml({
  version: '0.2',
  'run-as': RUNNER_USER,
  env: { variables: { HOME: `/Users/${RUNNER_USER}` } },
  phases: {
    install: {
      'run-as': 'root',
      commands: [
        // The image has no runner user; the build phase looks it up again when it switches to it.
        `id ${RUNNER_USER} || sysadminctl -addUser ${RUNNER_USER} -home /Users/${RUNNER_USER} -shell /bin/zsh -password "$(uuidgen)"`,
        // Probe: list the image's users and the Homebrew owner.
        `dscl . list /Users | grep -v '^_'`,
        'stat -f %Su /opt/homebrew',
        // Fleet instances are reused, so earlier root builds may have left root-owned tools behind.
        `mkdir -p /Users/${RUNNER_USER}/hostedtoolcache && chown -R ${RUNNER_USER} /Users/${RUNNER_USER}/hostedtoolcache`,
      ],
    },
  },
}).toBuildSpec();

/** Creates a CodeBuild-hosted GitHub Actions runner project for one repository. */
export class CodeBuildRunnerStack extends cdk.Stack {
  constructor(scope: Construct, id: string, props: CodeBuildRunnerStackProps) {
    super(scope, id, props);

    const logGroupArn = this.formatArn({
      service: 'logs',
      resource: 'log-group',
      resourceName: `/aws/codebuild/${props.projectName}*`,
      arnFormat: cdk.ArnFormat.COLON_RESOURCE_NAME,
    });

    // Workflow jobs run as this role, so it gets only what starting a runner needs.
    const role = new iam.Role(this, 'ServiceRole', {
      assumedBy: new iam.ServicePrincipal('codebuild.amazonaws.com'),
      inlinePolicies: {
        Runner: new iam.PolicyDocument({
          statements: [
            new iam.PolicyStatement({
              actions: ['codeconnections:GetConnection', 'codeconnections:GetConnectionToken'],
              resources: [props.connectionArn],
            }),
            new iam.PolicyStatement({
              actions: ['logs:CreateLogGroup', 'logs:CreateLogStream', 'logs:PutLogEvents'],
              resources: [logGroupArn],
            }),
          ],
        }),
      },
    });
    role.applyRemovalPolicy(cdk.RemovalPolicy.DESTROY);

    const filterGroup: codebuild.CfnProject.WebhookFilterProperty[] = [
      { type: 'EVENT', pattern: 'WORKFLOW_JOB_QUEUED' },
    ];
    if (props.allowedActorIds?.length) {
      filterGroup.push({ type: 'ACTOR_ACCOUNT_ID', pattern: `^(${props.allowedActorIds.join('|')})$` });
    }

    let projects: { id: string; name: string; environment: codebuild.CfnProject.EnvironmentProperty; buildSpec: string }[];
    if (props.macos) {
      // On-demand CodeBuild has no macOS, so the project runs on this reserved fleet. Bills while it exists.
      const fleet = new codebuild.CfnFleet(this, 'MacosFleet', {
        // -2: the previous fleet is still pending deletion (24-hour Mac minimum).
        name: `${props.projectName}-fleet-2`,
        environmentType: 'MAC_ARM',
        computeType: 'BUILD_GENERAL1_MEDIUM',
        imageId: 'aws/codebuild/macos-arm-base:26',
        baseCapacity: 1,
        overflowBehavior: 'QUEUE',
      });
      fleet.applyRemovalPolicy(cdk.RemovalPolicy.DESTROY);
      projects = [
        {
          id: 'MacosProject',
          name: props.projectName,
          environment: {
            type: 'MAC_ARM',
            computeType: 'BUILD_GENERAL1_MEDIUM',
            image: 'aws/codebuild/macos-arm-base:26',
            fleet: { fleetArn: fleet.attrArn },
          },
          buildSpec: MACOS_BUILDSPEC,
        },
      ];
    } else {
      projects = [
        {
          id: 'LinuxProject',
          name: props.projectName,
          // No hostKernel: CodeBuild rejects Windows label overrides on a project that sets one.
          environment: { type: 'LINUX_CONTAINER', computeType: 'BUILD_GENERAL1_LARGE', image: 'aws/codebuild/standard:8.0' },
          buildSpec: LINUX_BUILDSPEC,
        },
        {
          // Windows shares the Linux project's region, role and webhook filters.
          id: 'WindowsProject',
          name: `${props.projectName}-windows`,
          environment: {
            type: 'WINDOWS_EC2',
            computeType: 'BUILD_GENERAL1_LARGE',
            image: 'aws/codebuild/ami/windows-base:2022',
          },
          buildSpec: WINDOWS_BUILDSPEC,
        },
      ];
    }

    for (const { id, name, environment, buildSpec } of projects) {
      const project = new codebuild.CfnProject(this, id, {
        name,
        serviceRole: role.roleArn,
        source: {
          type: 'GITHUB',
          location: props.repositoryUrl,
          auth: { type: 'CODECONNECTIONS', resource: props.connectionArn },
          buildSpec,
        },
        artifacts: { type: 'NO_ARTIFACTS' },
        environment,
        // Without the WORKFLOW_JOB_QUEUED filter the webhook starts plain builds instead of runners.
        triggers: { webhook: true, buildType: 'BUILD', filterGroups: [filterGroup] },
      });
      project.applyRemovalPolicy(cdk.RemovalPolicy.DESTROY);
      new cdk.CfnOutput(this, `${id}RunsOnLabel`, {
        value: `codebuild-${name}-\${{ github.run_id }}-\${{ github.run_attempt }}`,
      });
    }
  }
}
