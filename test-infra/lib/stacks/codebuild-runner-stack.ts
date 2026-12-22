import * as cdk from 'aws-cdk-lib';
import { Construct } from 'constructs';
import * as codebuild from 'aws-cdk-lib/aws-codebuild';
import * as iam from 'aws-cdk-lib/aws-iam';

export interface CodeBuildRunnerStackProps extends cdk.StackProps {
  /** CodeConnections connection created outside CDK; this stack only references it. */
  readonly connectionArn: string;

  /** HTTPS URL of the GitHub repository whose workflow jobs the runner picks up. */
  readonly repositoryUrl: string;

  /** Must match the `codebuild-<projectName>-...` label in the workflows' `runs-on`. */
  readonly projectName: string;

  /** GitHub user IDs allowed to start jobs; when empty, any actor GitHub queues a job for can. */
  readonly allowedActorIds?: string[];
}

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

    const project = new codebuild.CfnProject(this, 'Project', {
      name: props.projectName,
      serviceRole: role.roleArn,
      source: {
        type: 'GITHUB',
        location: props.repositoryUrl,
        auth: { type: 'CODECONNECTIONS', resource: props.connectionArn },
      },
      artifacts: { type: 'NO_ARTIFACTS' },
      // No hostKernel: CodeBuild rejects Windows label overrides on a project that sets one.
      environment: {
        type: 'LINUX_CONTAINER',
        computeType: 'BUILD_GENERAL1_LARGE',
        image: 'aws/codebuild/standard:8.0',
        // setup-python's builds load libpython from this path, so the MCP stdio test servers can start.
        environmentVariables: [{ name: 'AGENT_TOOLSDIRECTORY', value: '/opt/hostedtoolcache' }],
      },
      // Without the WORKFLOW_JOB_QUEUED filter the webhook starts plain builds instead of runners.
      triggers: { webhook: true, buildType: 'BUILD', filterGroups: [filterGroup] },
    });
    project.applyRemovalPolicy(cdk.RemovalPolicy.DESTROY);

    new cdk.CfnOutput(this, 'RunsOnLabel', {
      value: `codebuild-${props.projectName}-\${{ github.run_id }}-\${{ github.run_attempt }}`,
    });
  }
}
